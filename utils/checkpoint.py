# utils/checkpoint.py

from pathlib import Path
import torch


def _clean_state_dict_keys(state_dict):
    """
    Remove torch.compile() wrapper prefix '_orig_mod.' if present.
    """
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            cleaned[k[len("_orig_mod."):]] = v
        else:
            cleaned[k] = v
    return cleaned


def save_checkpoint(path, model, optimizer=None, scaler=None, epoch=None, metrics=None, extra=None):
    """
    Save training checkpoint.

    Args:
        path: output checkpoint path
        model: model instance
        optimizer: optimizer instance or None
        scaler: AMP scaler or None
        epoch: current epoch or None
        metrics: dict of metrics or None
        extra: any extra dict to save, e.g. args/config/source_to_idx
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # If model was wrapped by torch.compile, prefer original module state_dict keys
    if hasattr(model, "_orig_mod"):
        model_state = model._orig_mod.state_dict()
    else:
        model_state = model.state_dict()

    ckpt = {
        "model_state_dict": model_state,
        "epoch": epoch,
        "metrics": metrics if metrics is not None else {},
    }

    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()

    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()

    if extra is not None:
        ckpt["extra"] = extra

        # convenience: flatten common fields too
        if isinstance(extra, dict):
            for key in ["args", "config", "source_to_idx"]:
                if key in extra:
                    ckpt[key] = extra[key]

    torch.save(ckpt, path)


def load_checkpoint(path, model=None, optimizer=None, scaler=None, map_location="cpu", strict=True):
    """
    Load checkpoint and restore model/optimizer/scaler if provided.
    """
    ckpt = torch.load(path, map_location=map_location)

    if model is not None:
        state_dict = ckpt["model_state_dict"]
        state_dict = _clean_state_dict_keys(state_dict)
        model.load_state_dict(state_dict, strict=strict)

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    return ckpt