import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset import DeepfakeHybridDataset, scan_dataset, summarize_records
from engine.evaluator import evaluate
from engine.trainer import run_train_epoch
from models.hybrid_detector import HybridDeepfakeNet, set_backbone_trainable
from utils.checkpoint import save_checkpoint

from utils.seed import set_seed
from utils.visualization import save_confusion_and_report


def parse_args():
    parser = argparse.ArgumentParser(description='Train hybrid spatial-spectral deepfake detector')
    parser.add_argument('--train_root', type=str, required=True)
    parser.add_argument('--val_root', type=str, required=True)
    parser.add_argument('--out_dir', type=str, default='./runs/exp1')
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--source_loss_weight', type=float, default=0.05)
    parser.add_argument('--freeze_backbone_epochs', type=int, default=2)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--train_classes', nargs='+', default=None, help='Optional list of top-level subclass/source folders to include from train_root')
    parser.add_argument('--val_classes', nargs='+', default=None, help='Optional list of top-level subclass/source folders to include from val_root')

    parser.add_argument('--pretrained_backbone', action='store_true')
    parser.add_argument('--use_source_head', action='store_true')
    parser.add_argument('--amp', action='store_true')
    return parser.parse_args()


def save_history_csv(history, path: Path):
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def main():
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'train_args.json', 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2)

    train_records, source_to_idx = scan_dataset(
    args.train_root,
    selected_classes=args.train_classes
    )
    val_records, _ = scan_dataset(
    args.val_root,
    selected_classes=args.val_classes,
    )

    summarize_records(train_records, 'Train dataset')
    summarize_records(val_records, 'Validation dataset')

    train_ds = DeepfakeHybridDataset(train_records, image_size=args.image_size, train=True)
    val_ds = DeepfakeHybridDataset(val_records, image_size=args.image_size, train=False)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=(args.num_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=(args.num_workers > 0))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = bool(args.amp and device.type == 'cuda')

    model = HybridDeepfakeNet(
        source_classes=max(len(source_to_idx), 1),
        pretrained=args.pretrained_backbone,
        use_source_head=args.use_source_head,
    )
    #model = torch.compile(model)
    model.to(device)

    criterion_binary = nn.BCEWithLogitsLoss()
    criterion_source = nn.CrossEntropyLoss() if args.use_source_head else None

    optimizer = torch.optim.AdamW(
    [
        {"params": model.spatial.parameters(), "lr": 1e-5},
        {"params": model.frequency.parameters(), "lr": 1e-4},
        {"params": model.head.parameters(), "lr": 1e-4},
    ],
    weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    #torch.backends.cudnn.benchmark = True
    #torch.set_float32_matmul_precision('high')
    start_epoch = 1
    best_auc = -float("inf")
    best_f1 = -float("inf")

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)

        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    
        start_epoch = ckpt["epoch"] + 1

        if "metrics" in ckpt:
            best_auc = ckpt["metrics"].get("auc", -float("inf"))
    history = []

    for epoch in range(start_epoch, args.epochs + 1):
        backbone_trainable = epoch > args.freeze_backbone_epochs
        set_backbone_trainable(model, backbone_trainable)

        print(f'\nEpoch [{epoch}/{args.epochs}]')
        print(f'  backbone trainable: {backbone_trainable}')

        train_metrics, _, _, _ = run_train_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            criterion_binary=criterion_binary,
            criterion_source=criterion_source,
            source_loss_weight=args.source_loss_weight,
            threshold=args.threshold,
            use_amp=use_amp,
            use_source_loss=args.use_source_head,
            epoch=epoch,
            total_epochs=args.epochs,
        )

        val_metrics, val_y_true, val_y_prob, _ = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            criterion_binary=criterion_binary,
            criterion_source=criterion_source,
            source_loss_weight=args.source_loss_weight,
            threshold=args.threshold,
            use_amp=use_amp,
            use_source_loss=args.use_source_head,
        )

        row = {
            'epoch': epoch,
            'train_loss': train_metrics['loss'],
            'train_acc': train_metrics['accuracy'],
            'train_precision': train_metrics['precision'],
            'train_recall': train_metrics['recall'],
            'train_f1': train_metrics['f1'],
            'train_auc': train_metrics['auc'],
            'val_loss': val_metrics['loss'],
            'val_acc': val_metrics['accuracy'],
            'val_precision': val_metrics['precision'],
            'val_recall': val_metrics['recall'],
            'val_f1': val_metrics['f1'],
            'val_auc': val_metrics['auc'],
        }
        history.append(row)
        save_history_csv(history, out_dir / 'history.csv')

        print(
            f"  train | loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']:.4f} f1={train_metrics['f1']:.4f} auc={train_metrics['auc']:.4f}"
        )
        print(
            f"  val   | loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']:.4f} f1={val_metrics['f1']:.4f} auc={val_metrics['auc']:.4f}"
        )

        extra = {'source_to_idx': source_to_idx, 'args': vars(args)}
        save_checkpoint(out_dir / 'last.pt', model, optimizer, scaler, epoch, val_metrics, extra=extra)

        val_auc = val_metrics['auc']
        if not np.isnan(val_auc) and val_auc > best_auc:
            best_auc = val_auc
            save_checkpoint(out_dir / 'best_auc.pt', model, optimizer, scaler, epoch, val_metrics, extra=extra)
            save_confusion_and_report(val_y_true, val_y_prob, out_dir / 'reports', 'val_best_auc', threshold=args.threshold)

        val_f1 = val_metrics['f1']
        if not np.isnan(val_f1) and val_f1 > best_f1:
            best_f1 = val_f1
            save_checkpoint(out_dir / 'best_f1.pt', model, optimizer, scaler, epoch, val_metrics, extra=extra)

    print(f'\nTraining complete. Best checkpoints saved under: {out_dir}')


if __name__ == '__main__':
    main()
