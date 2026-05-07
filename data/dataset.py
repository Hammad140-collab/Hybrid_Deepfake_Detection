# data/dataset.py

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

from data.transforms import build_train_pil_transform, build_eval_pil_transform


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMG_EXTS


def scan_dataset(
    root: str,
    selected_classes: Optional[List[str]] = None,
) -> Tuple[List[Dict], Dict[str, int]]:
    """
    Supports:
    1) root/subclass/0_real/*.jpg and root/subclass/1_fake/*.jpg
    2) root/0_real/*.jpg and root/1_fake/*.jpg
    3) also accepts real/fake for flexibility

    Returns records:
    {
        "path": "...",
        "binary_label": 0 or 1,   # real=0, fake=1
        "source_name": "...",
        "source_id": int
    }
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    records: List[Dict] = []

    real_names = ["0_real", "real"]
    fake_names = ["1_fake", "fake"]

    # ---------- Case A: flat binary layout ----------
    flat_has_structure = False
    for rn in real_names:
        for fn in fake_names:
            if (root / rn).exists() and (root / fn).exists():
                flat_has_structure = True

                if selected_classes:
                    raise ValueError(
                        "Class filtering was requested, but dataset is flat "
                        "(root/0_real and root/1_fake) with no top-level subclasses."
                    )

                real_dir = root / rn
                fake_dir = root / fn

                for p in sorted(real_dir.rglob("*")):
                    if is_image_file(p):
                        records.append(
                            {
                                "path": str(p),
                                "binary_label": 0,
                                "source_name": "unknown",
                            }
                        )

                for p in sorted(fake_dir.rglob("*")):
                    if is_image_file(p):
                        records.append(
                            {
                                "path": str(p),
                                "binary_label": 1,
                                "source_name": "unknown",
                            }
                        )
                break
        if flat_has_structure:
            break

    # ---------- Case B: nested subclass/source folders ----------
    if not flat_has_structure:
        source_dirs = sorted([p for p in root.iterdir() if p.is_dir()])

        available_classes = [p.name for p in source_dirs]

        if selected_classes:
            missing = sorted(set(selected_classes) - set(available_classes))
            if missing:
                raise ValueError(
                    f"Requested classes not found in {root}: {missing}. "
                    f"Available classes: {available_classes}"
                )
            source_dirs = [p for p in source_dirs if p.name in selected_classes]

        for source_dir in source_dirs:
            real_dir = None
            fake_dir = None

            for rn in real_names:
                candidate = source_dir / rn
                if candidate.exists():
                    real_dir = candidate
                    break

            for fn in fake_names:
                candidate = source_dir / fn
                if candidate.exists():
                    fake_dir = candidate
                    break

            if real_dir is not None:
                for p in sorted(real_dir.rglob("*")):
                    if is_image_file(p):
                        records.append(
                            {
                                "path": str(p),
                                "binary_label": 0,
                                "source_name": source_dir.name,
                            }
                        )

            if fake_dir is not None:
                for p in sorted(fake_dir.rglob("*")):
                    if is_image_file(p):
                        records.append(
                            {
                                "path": str(p),
                                "binary_label": 1,
                                "source_name": source_dir.name,
                            }
                        )

    if len(records) == 0:
        raise RuntimeError(
            f"No images found under {root}. Expected either:\n"
            f"  root/0_real and root/1_fake\n"
            f"or\n"
            f"  root/subclass/0_real and root/subclass/1_fake"
        )

    source_names = sorted({r["source_name"] for r in records})
    source_to_idx = {name: i for i, name in enumerate(source_names)}

    for r in records:
        r["source_id"] = source_to_idx[r["source_name"]]

    return records, source_to_idx


def split_records(
    records: List[Dict],
    val_size: float,
    seed: int,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Stratify on combined (source, binary) so validation keeps
    both source balance and real/fake balance.
    """
    indices = np.arange(len(records))
    strata = [f"{r['source_name']}__{r['binary_label']}" for r in records]

    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_size,
        random_state=seed,
        stratify=strata,
    )

    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]
    return train_records, val_records


def summarize_records(records: List[Dict], name: str) -> None:
    total = len(records)
    n_real = sum(r["binary_label"] == 0 for r in records)
    n_fake = sum(r["binary_label"] == 1 for r in records)
    sources = sorted({r["source_name"] for r in records})

    print(f"\n{name}")
    print(f"  total: {total}")
    print(f"  real : {n_real}")
    print(f"  fake : {n_fake}")
    print(f"  sources ({len(sources)}): {sources}")


class DeepfakeHybridDataset(Dataset):
    """
    Dataset for hybrid detector where:
    - RGB is returned
    - FFT is NOT built here anymore
    - frequency features are computed inside the model
    """
    def __init__(
        self,
        records: List[Dict],
        image_size: int = 224,
        train: bool = False,
    ):
        self.records = records
        self.image_size = image_size
        self.train = train

        self.rgb_normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

        if train:
            self.pil_transform = build_train_pil_transform(image_size)
        else:
            self.pil_transform = build_eval_pil_transform(image_size)

        self.to_tensor = transforms.ToTensor()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]

        img = Image.open(rec["path"]).convert("RGB")
        img = self.pil_transform(img)

        rgb_01 = self.to_tensor(img)          # [3, H, W] in [0,1]
        rgb = self.rgb_normalize(rgb_01)      # normalized for pretrained backbone

        label = torch.tensor(rec["binary_label"], dtype=torch.float32)
        source = torch.tensor(rec["source_id"], dtype=torch.long)

        return {
            "rgb": rgb,
            "freq": torch.empty(0),   # dummy placeholder; model now ignores it
            "label": label,
            "source": source,
            "path": rec["path"],
        }