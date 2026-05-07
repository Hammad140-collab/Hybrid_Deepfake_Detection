import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset import DeepfakeHybridDataset, scan_dataset
from engine.evaluator import evaluate
from models.hybrid_detector import HybridDeepfakeNet
from utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_root", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_prefix", type=str, default="val")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--classes", nargs="+", default=None)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
    source_to_idx = raw_ckpt.get("source_to_idx", {"unknown": 0})
    train_args = raw_ckpt.get("args", {}) or raw_ckpt.get("config", {})

    use_source_head = bool(train_args.get("use_source_head", False))
    pretrained_backbone = bool(
        train_args.get("pretrained_backbone", train_args.get("pretrained", False))
    )

    records, _ = scan_dataset(args.val_root, selected_classes=args.classes)
    ds = DeepfakeHybridDataset(records, image_size=args.image_size, train=False)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.num_workers > 0),
    )

    model = HybridDeepfakeNet(
        source_classes=max(len(source_to_idx), 1),
        pretrained=pretrained_backbone,
        use_source_head=use_source_head,
    ).to(device)
    load_checkpoint(args.checkpoint, model=model, map_location=device)

    criterion_binary = nn.BCEWithLogitsLoss()

    metrics, y_true, y_prob, logits = evaluate(
        model=model,
        loader=loader,
        device=device,
        criterion_binary=criterion_binary,
        criterion_source=None,
        source_loss_weight=0.0,
        threshold=0.5,
        use_amp=use_amp,
        use_source_loss=False,
        return_logits=True,
    )

    np.save(f"{args.out_prefix}_y_true.npy", y_true)
    np.save(f"{args.out_prefix}_logits.npy", logits)
    print("Saved:", f"{args.out_prefix}_y_true.npy", f"{args.out_prefix}_logits.npy")
    print(metrics)


if __name__ == "__main__":
    main()