import numpy as np
import torch

from utils.metrics import compute_binary_metrics

def run_train_epoch(
    model,
    loader,
    device,
    optimizer,
    scaler,
    criterion_binary,
    criterion_source,
    source_loss_weight,
    threshold,
    use_amp,
    use_source_loss=True,
    epoch=1,
    total_epochs=1,
):
    model.train()

    running_loss = 0.0
    n_samples = 0

    all_true = []
    all_prob = []
    all_pred = []

    total_batches = len(loader)

    for batch_idx, batch in enumerate(loader, start=1):
        rgb = batch["rgb"].to(device, non_blocking=True)#.to(memory_format = torch.channels_last)
        freq = batch["freq"].to(device, non_blocking=True)#.to(memory_format = torch.channels_last)
        labels = batch["label"].to(device, non_blocking=True)
        sources = batch["source"].to(device, non_blocking=True)
        #model.to(memory_format = torch.channels_last)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(rgb, freq)
            binary_logits = outputs["binary_logits"]

            loss_bin = criterion_binary(binary_logits, labels)
            loss = loss_bin

            if (
                getattr(model, "use_source_head", False)
                and criterion_source is not None
                and use_source_loss
                and "source_logits" in outputs
            ):
                loss_src = criterion_source(outputs["source_logits"], sources)
                loss = loss + source_loss_weight * loss_src

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        probs = torch.sigmoid(binary_logits)
        preds = (probs >= threshold).long()

        bs = labels.size(0)
        running_loss += loss.detach().item() * bs
        n_samples += bs

        all_true.append(labels.detach().cpu().numpy().astype(np.int64))
        all_prob.append(probs.detach().cpu().numpy())
        all_pred.append(preds.detach().cpu().numpy())

        avg_loss = running_loss / max(n_samples, 1)

        # live batch update
        print(
            f"\rEpoch [{epoch}/{total_epochs}] "
            f"Batch [{batch_idx}/{total_batches}] "
            f"Samples: {n_samples} "
            f"Avg Loss: {avg_loss:.4f}",
            end="",
            flush=True,
        )

    print()  # move to next line after epoch finishes

    y_true = np.concatenate(all_true, axis=0)
    y_prob = np.concatenate(all_prob, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)

    metrics = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    metrics["loss"] = running_loss / max(n_samples, 1)

    return metrics, y_true, y_prob, y_pred