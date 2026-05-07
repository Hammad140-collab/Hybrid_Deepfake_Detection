import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset import DeepfakeHybridDataset, scan_dataset, summarize_records
from engine.evaluator import evaluate
from models.hybrid_detector import HybridDeepfakeNet
from utils.calibration import load_temperature
from utils.checkpoint import load_checkpoint
from utils.visualization import save_confusion_and_report


def parse_args():
    parser = argparse.ArgumentParser(description="Test trained checkpoint on a separate test set")
    parser.add_argument("--test_root", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./test_results")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Optional list of top-level subclass/source folders to include from test_root",
    )
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--temperature_file", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
    source_to_idx = raw_ckpt.get("source_to_idx", {"unknown": 0})

    train_args = raw_ckpt.get("args", {})
    if not train_args:
        train_args = raw_ckpt.get("config", {})

    use_source_head = bool(train_args.get("use_source_head", False))
    pretrained_backbone = bool(
        train_args.get("pretrained_backbone", train_args.get("pretrained", False))
    )

    test_records, _ = scan_dataset(
        args.test_root,
        selected_classes=args.classes,
    )
    summarize_records(test_records, "Test dataset")

    test_ds = DeepfakeHybridDataset(
        test_records,
        image_size=args.image_size,
        train=False,
    )

    test_loader = DataLoader(
        test_ds,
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

    temperature = None
    if args.temperature_file is not None:
        temperature = load_temperature(args.temperature_file)
        print(f"Using temperature: {temperature:.6f}")

    metrics, y_true, y_prob, _ = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        criterion_binary=criterion_binary,
        criterion_source=None,
        source_loss_weight=0.0,
        threshold=args.threshold,
        use_amp=use_amp,
        use_source_loss=False,
        temperature=temperature,   # <-- this is the important part
    )

    print(
        f"Test | loss={metrics['loss']:.4f} "
        f"acc={metrics['accuracy']:.4f} "
        f"precision={metrics['precision']:.4f} "
        f"recall={metrics['recall']:.4f} "
        f"f1={metrics['f1']:.4f} "
        f"auc={metrics['auc']:.4f}"
    )

    save_confusion_and_report(
        y_true=y_true,
        y_prob=y_prob,
        out_dir=out_dir,
        split_name="test",
        threshold=args.threshold,
    )

    metrics_to_save = dict(metrics)
    if temperature is not None:
        metrics_to_save["temperature"] = float(temperature)

    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_to_save, f, indent=2)


if __name__ == "__main__":
    main()