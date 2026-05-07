from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix


def save_confusion_and_report(y_true: np.ndarray, y_prob: np.ndarray, out_dir: Path, split_name: str, threshold: float = 0.5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (y_prob >= threshold).astype(np.int64)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['real', 'fake'])
    disp.plot(ax=ax, colorbar=False, values_format='d')
    ax.set_title(f'{split_name} confusion matrix')
    plt.tight_layout()
    fig.savefig(out_dir / f'{split_name}_confusion_matrix.png', dpi=200)
    plt.close(fig)

    cm_norm = confusion_matrix(y_true, y_pred, labels=[0, 1], normalize='true')
    fig, ax = plt.subplots(figsize=(5, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=['real', 'fake'])
    disp.plot(ax=ax, colorbar=False, values_format='.3f')
    ax.set_title(f'{split_name} confusion matrix (normalized)')
    plt.tight_layout()
    fig.savefig(out_dir / f'{split_name}_confusion_matrix_normalized.png', dpi=200)
    plt.close(fig)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=['real', 'fake'],
        digits=4,
        zero_division=0,
    )
    with open(out_dir / f'{split_name}_classification_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    np.save(out_dir / f'{split_name}_y_true.npy', y_true)
    np.save(out_dir / f'{split_name}_y_prob.npy', y_prob)
    np.save(out_dir / f'{split_name}_y_pred.npy', y_pred)
