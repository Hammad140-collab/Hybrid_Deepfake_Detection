import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    criterion_binary,
    criterion_source=None,
    source_loss_weight=0.0,
    threshold=0.5,
    use_amp=False,
    use_source_loss=False,
    return_logits=False,
    temperature=None,
):
    model.eval()

    total_loss = 0.0
    total_items = 0

    all_y_true = []
    all_y_prob = []
    all_logits = []

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        freq = batch["freq"].to(device, non_blocking=True) if hasattr(batch["freq"], "to") else batch["freq"]
        y = batch["label"].to(device, non_blocking=True).float()
        source = batch["source"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(rgb, freq)
            logits = outputs["binary_logits"]

            if temperature is not None:
                logits = logits / max(float(temperature), 1e-6)

            loss = criterion_binary(logits, y)

            if use_source_loss and getattr(model, "use_source_head", False) and "source_logits" in outputs:
                if criterion_source is not None:
                    loss_source = criterion_source(outputs["source_logits"], source)
                    loss = loss + source_loss_weight * loss_source

        probs = torch.sigmoid(logits)

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        total_items += batch_size

        all_y_true.append(y.detach().cpu().numpy())
        all_y_prob.append(probs.detach().cpu().numpy())

        if return_logits:
            all_logits.append(outputs["binary_logits"].detach().cpu().numpy())  # raw logits before temp

    y_true = np.concatenate(all_y_true)
    y_prob = np.concatenate(all_y_prob)
    y_pred = (y_prob >= threshold).astype(np.int64)

    metrics = {
        "loss": total_loss / max(total_items, 1),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob),
    }

    if return_logits:
        logits_np = np.concatenate(all_logits)
        return metrics, y_true, y_prob, logits_np

    return metrics, y_true, y_prob, None