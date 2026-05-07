import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset import DeepfakeHybridDataset, scan_dataset, summarize_records
from engine.evaluator import evaluate
from models.hybrid_detector import HybridDeepfakeNet
from utils.checkpoint import load_checkpoint
from utils.visualization import save_confusion_and_report


def parse_args():
    parser = argparse.ArgumentParser(description='Validate trained checkpoint on a validation set')
    parser.add_argument('--val_root', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--out_dir', type=str, default='./validation_results')
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--classes', nargs='+', default=None, help='Optional list of top-level subclass/source folders to include from val_root')
    parser.add_argument('--amp', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = bool(args.amp and device.type == 'cuda')

    raw_ckpt = torch.load(args.checkpoint, map_location='cpu')
    source_to_idx = raw_ckpt.get('source_to_idx', {'unknown': 0})
    train_args = raw_ckpt.get('args', {})
    use_source_head = bool(train_args.get('use_source_head', False))
    pretrained_backbone = bool(train_args.get('pretrained_backbone', False))

    val_records, _ = scan_dataset(
        args.val_root,
        source_to_idx=source_to_idx,
        strict_sources=use_source_head,
        selected_sources=args.classes,
    )
    summarize_records(val_records, 'Validation dataset')

    val_ds = DeepfakeHybridDataset(val_records, image_size=args.image_size, train=False)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.num_workers > 0),
    )

    model = HybridDeepfakeNet(
        source_classes=max(len(source_to_idx), 1),
        pretrained_backbone=pretrained_backbone,
        use_source_head=use_source_head,
    ).to(device)
    load_checkpoint(args.checkpoint, model=model, map_location=device)

    criterion_binary = nn.BCEWithLogitsLoss()
    criterion_source = nn.CrossEntropyLoss() if use_source_head else None

    metrics, y_true, y_prob, _ = evaluate(
        model=model,
        loader=val_loader,
        device=device,
        criterion_binary=criterion_binary,
        criterion_source=criterion_source,
        source_loss_weight=float(train_args.get('source_loss_weight', 0.2)),
        threshold=args.threshold,
        use_amp=use_amp,
        use_source_loss=use_source_head,
    )

    print(
        f"Validation | loss={metrics['loss']:.4f} acc={metrics['accuracy']:.4f} precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} f1={metrics['f1']:.4f} auc={metrics['auc']:.4f}"
    )

    save_confusion_and_report(y_true, y_prob, out_dir, 'validation', threshold=args.threshold)
    with open(out_dir / 'validation_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)


if __name__ == '__main__':
    main()
