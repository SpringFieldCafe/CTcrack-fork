import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DETAILED_METRICS = ROOT / "outputs" / "eval_metrics" / "eval_threshold_metrics.csv"
RESULTS_PRF = ROOT / "results.prf"
OUTPUT_DIR = ROOT / "outputs" / "eval_metrics"
SUMMARY_PATH = OUTPUT_DIR / "eval_metrics_summary.txt"
PLOT_KEYS = ["precision", "recall", "f1", "iou"]


def read_detailed_metrics(path):
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            row = {}
            for key, value in raw.items():
                if value is None or value == "":
                    row[key] = None
                    continue
                row[key] = float(value)
            rows.append(row)
    if not rows:
        raise RuntimeError(f"No metric rows were parsed from {path}.")
    return rows, "detailed"


def read_prf(path):
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            threshold, precision, recall, f1 = [float(value) for value in parts[:4]]
            rows.append(
                {
                    "threshold": threshold,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }
            )
    if not rows:
        raise RuntimeError(f"No metric rows were parsed from {path}.")
    return rows, "prf"


def read_metrics():
    if DETAILED_METRICS.exists():
        return read_detailed_metrics(DETAILED_METRICS)
    if RESULTS_PRF.exists():
        return read_prf(RESULTS_PRF)
    raise FileNotFoundError(
        "Missing evaluation metrics. Run `python -u evaluate_crack.py` first."
    )


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["threshold", "precision", "recall", "f1", "tp", "fp", "tn", "fn", "fpr", "tpr", "iou"]
    present_keys = [key for key in keys if any(key in row for row in rows)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=present_keys)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in present_keys} for row in rows)


def save_current_figure(name):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / name, dpi=300)
    plt.close()


def has_keys(rows, *keys):
    return all(any(row.get(key) is not None for row in rows) for key in keys)


def plot_precision_recall(rows):
    plt.figure(figsize=(7.2, 5.4))
    plt.plot(
        [row["recall"] for row in rows],
        [row["precision"] for row in rows],
        linewidth=2,
        marker="o",
        markersize=3,
        label="PR curve",
    )
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0, 1.02)
    plt.ylim(0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_current_figure("precision_recall_curve.png")


def plot_roc(rows):
    if not has_keys(rows, "fpr", "tpr"):
        return False
    plt.figure(figsize=(7.2, 5.4))
    plt.plot(
        [row["fpr"] for row in rows],
        [row["tpr"] for row in rows],
        linewidth=2,
        marker="o",
        markersize=3,
        label="ROC curve",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.xlim(0, 1.02)
    plt.ylim(0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_current_figure("roc_curve.png")
    return True


def plot_threshold_curves(rows):
    x = [row["threshold"] for row in rows]

    plt.figure(figsize=(8.5, 5.2))
    for key in PLOT_KEYS:
        if has_keys(rows, key):
            plt.plot(x, [row[key] for row in rows], label=key.upper(), linewidth=2)
    plt.title("Metrics by Threshold")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_current_figure("threshold_metrics.png")

    best = max(rows, key=lambda row: row["f1"])
    plt.figure(figsize=(8.5, 5.2))
    plt.plot(x, [row["f1"] for row in rows], color="tab:green", linewidth=2, label="F1")
    plt.scatter([best["threshold"]], [best["f1"]], color="red", zorder=5)
    plt.annotate(
        "best F1={:.4f}\nth={:.2f}".format(best["f1"], best["threshold"]),
        (best["threshold"], best["f1"]),
        textcoords="offset points",
        xytext=(8, 8),
    )
    plt.title("F1 by Threshold")
    plt.xlabel("Threshold")
    plt.ylabel("F1")
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_current_figure("f1_threshold_curve.png")

    if has_keys(rows, "iou"):
        best_iou = max(rows, key=lambda row: row["iou"])
        plt.figure(figsize=(8.5, 5.2))
        plt.plot(x, [row["iou"] for row in rows], color="tab:blue", linewidth=2, label="IoU")
        plt.scatter([best_iou["threshold"]], [best_iou["iou"]], color="red", zorder=5)
        plt.annotate(
            "best IoU={:.4f}\nth={:.2f}".format(best_iou["iou"], best_iou["threshold"]),
            (best_iou["threshold"], best_iou["iou"]),
            textcoords="offset points",
            xytext=(8, 8),
        )
        plt.title("IoU by Threshold")
        plt.xlabel("Threshold")
        plt.ylabel("IoU")
        plt.xlim(0, 1.0)
        plt.ylim(0, 1.02)
        plt.grid(True, alpha=0.3)
        plt.legend()
        save_current_figure("iou_threshold_curve.png")
        return True
    return False


def write_summary(rows, source_type, roc_saved, iou_saved):
    best = max(rows, key=lambda row: row["f1"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        handle.write("Evaluation metrics summary\n")
        handle.write(f"Source type: {source_type}\n")
        handle.write("Best threshold by F1: {:.4f}\n".format(best["threshold"]))
        handle.write("Best precision: {:.4f}\n".format(best["precision"]))
        handle.write("Best recall: {:.4f}\n".format(best["recall"]))
        handle.write("Best F1: {:.4f}\n".format(best["f1"]))
        if best.get("iou") is not None:
            handle.write("IoU at best F1 threshold: {:.4f}\n".format(best["iou"]))
        handle.write("ROC generated: {}\n".format("yes" if roc_saved else "no"))
        handle.write("IoU curve generated: {}\n".format("yes" if iou_saved else "no"))
        if source_type == "prf":
            handle.write(
                "Only PR/F1 figures were generated because results.prf does not contain TP/FP/TN/FN. "
                "Run the updated evaluate_crack.py to create eval_threshold_metrics.csv for ROC and IoU.\n"
            )


def main():
    rows, source_type = read_metrics()
    write_csv(rows, OUTPUT_DIR / "eval_metrics_for_plot.csv")
    plot_precision_recall(rows)
    roc_saved = plot_roc(rows)
    iou_saved = plot_threshold_curves(rows)
    write_summary(rows, source_type, roc_saved, iou_saved)
    print(f"Saved eval metric figures: {OUTPUT_DIR}")
    print(f"Metric source: {source_type}")


if __name__ == "__main__":
    main()
