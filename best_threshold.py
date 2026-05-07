import argparse
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)


def compute_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(np.int64)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = rec
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    youdens_j = tpr + tnr - 1.0

    return {
        "threshold": threshold,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "balanced_accuracy": bal_acc,
        "youdens_j": youdens_j,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--y_true", type=str, required=True, help="Path to y_true.npy")
    parser.add_argument("--y_prob", type=str, required=True, help="Path to y_prob.npy")
    parser.add_argument("--step", type=float, default=0.01, help="Threshold step size")
    args = parser.parse_args()

    y_true = np.load(args.y_true)
    y_prob = np.load(args.y_prob)

    if y_true.ndim > 1:
        y_true = y_true.reshape(-1)
    if y_prob.ndim > 1:
        y_prob = y_prob.reshape(-1)

    auc = roc_auc_score(y_true, y_prob)
    print(f"\nAUC: {auc:.4f}")

    thresholds = np.arange(0.001, 0.50, 0.001)

    all_results = []
    for thr in thresholds:
        result = compute_metrics(y_true, y_prob, thr)
        all_results.append(result)

    best_f1 = max(all_results, key=lambda x: x["f1"])
    best_bal_acc = max(all_results, key=lambda x: x["balanced_accuracy"])
    best_j = max(all_results, key=lambda x: x["youdens_j"])

    def print_result(title, r):
        print(f"\n{title}")
        print(f"  threshold          : {r['threshold']:.2f}")
        print(f"  accuracy           : {r['accuracy']:.4f}")
        print(f"  precision          : {r['precision']:.4f}")
        print(f"  recall             : {r['recall']:.4f}")
        print(f"  f1                 : {r['f1']:.4f}")
        print(f"  balanced_accuracy  : {r['balanced_accuracy']:.4f}")
        print(f"  youdens_j          : {r['youdens_j']:.4f}")
        print(f"  tn={r['tn']} fp={r['fp']} fn={r['fn']} tp={r['tp']}")

    print_result("Best by F1", best_f1)
    print_result("Best by Balanced Accuracy", best_bal_acc)
    print_result("Best by Youden's J", best_j)

    print("\nRecommended:")
    print("- Use Best by F1 if you want best fake detection tradeoff.")
    print("- Use Best by Balanced Accuracy if you want fairer real/fake balance.")
    print("- Use Best by Youden's J for a classic ROC-based operating point.")


if __name__ == "__main__":
    main()