import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
LOSS_LOG = ROOT / "checkpoints" / "loss_log.txt"
AUDIT_LOG = ROOT / "checkpoints" / "audit_log.jsonl"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
CSV_PATH = OUTPUT_DIR / "training_curve_data.csv"

RUN_RE = re.compile(r"=+\s*Training loss \((.*?)\)\s*=+")
TRAIN_RE = re.compile(
    r"\(epoch:\s*(\d+),\s*iters:\s*(\d+)\)\s*mean_loss:\s*([0-9.]+)\s*lr:\s*([0-9.eE+-]+)"
)
VAL_RE = re.compile(r"validation on epoch>>\s*(\d+),\s*mean tloss>>\s*([0-9.]+)")
BEST_RE = re.compile(r"best_val_loss=([0-9.]+)")


def parse_loss_log(path):
    runs = []
    current = None
    pending_best = None

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            run_match = RUN_RE.search(line)
            if run_match:
                current = {
                    "run_id": len(runs) + 1,
                    "run_start_time": run_match.group(1),
                    "epochs": {},
                }
                runs.append(current)
                continue

            if current is None:
                continue

            train_match = TRAIN_RE.search(line)
            if train_match:
                epoch = int(train_match.group(1))
                current["epochs"].setdefault(epoch, {})
                current["epochs"][epoch].update(
                    {
                        "epoch": epoch,
                        "iters": int(train_match.group(2)),
                        "train_loss": float(train_match.group(3)),
                        "lr": float(train_match.group(4)),
                    }
                )
                continue

            val_match = VAL_RE.search(line)
            if val_match:
                epoch = int(val_match.group(1))
                current["epochs"].setdefault(epoch, {})
                current["epochs"][epoch].update(
                    {
                        "epoch": epoch,
                        "val_loss": float(val_match.group(2)),
                    }
                )
                continue

            best_match = BEST_RE.search(line)
            if best_match:
                pending_best = float(best_match.group(1))
                if current["epochs"]:
                    last_epoch = max(current["epochs"])
                    current["epochs"][last_epoch]["best_val_loss"] = pending_best

    return runs


def parse_audit_log(path):
    records = []
    if not path.exists():
        return records

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def build_curve_rows(runs):
    rows = []
    global_epoch = 0
    best_so_far = None

    for run in runs:
        for epoch in sorted(run["epochs"]):
            item = run["epochs"][epoch]
            if "train_loss" not in item and "val_loss" not in item:
                continue

            global_epoch += 1
            val_loss = item.get("val_loss")
            is_best = False
            if val_loss is not None and (best_so_far is None or val_loss < best_so_far):
                best_so_far = val_loss
                is_best = True

            rows.append(
                {
                    "run_id": run["run_id"],
                    "run_start_time": run["run_start_time"],
                    "epoch": item.get("epoch", epoch),
                    "global_epoch": global_epoch,
                    "train_loss": item.get("train_loss"),
                    "val_loss": val_loss,
                    "lr": item.get("lr"),
                    "is_best": is_best,
                    "best_val_loss_so_far": best_so_far,
                }
            )

    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_id",
        "run_start_time",
        "epoch",
        "global_epoch",
        "train_loss",
        "val_loss",
        "lr",
        "is_best",
        "best_val_loss_so_far",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_current_figure(name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / name, dpi=300)
    plt.close()


def values(rows, key):
    return [row[key] for row in rows if row.get(key) is not None]


def x_for(rows, key):
    return [row["global_epoch"] for row in rows if row.get(key) is not None]


def plot_loss_curves(rows):
    plt.figure(figsize=(10, 5.5))
    plt.plot(x_for(rows, "train_loss"), values(rows, "train_loss"), label="Train loss", marker="o", linewidth=1.8)
    plt.plot(x_for(rows, "val_loss"), values(rows, "val_loss"), label="Validation loss", marker="s", linewidth=1.8)

    best_rows = [row for row in rows if row.get("is_best") and row.get("val_loss") is not None]
    if best_rows:
        best = min(best_rows, key=lambda row: row["val_loss"])
        plt.scatter([best["global_epoch"]], [best["val_loss"]], color="red", zorder=5, label="Best val loss")
        plt.annotate(
            f"best={best['val_loss']:.6f}",
            (best["global_epoch"], best["val_loss"]),
            textcoords="offset points",
            xytext=(8, 8),
        )

    plt.title("Training and Validation Loss")
    plt.xlabel("Global epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_current_figure("training_validation_loss.png")


def plot_best_val_loss(rows):
    data = [row for row in rows if row.get("best_val_loss_so_far") is not None]
    plt.figure(figsize=(10, 5.5))
    plt.plot(
        [row["global_epoch"] for row in data],
        [row["best_val_loss_so_far"] for row in data],
        marker="o",
        linewidth=1.8,
        color="tab:green",
        label="Best validation loss so far",
    )
    plt.title("Best Validation Loss Over Training")
    plt.xlabel("Global epoch")
    plt.ylabel("Best validation loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_current_figure("best_val_loss.png")


def plot_learning_rate(rows):
    data = [row for row in rows if row.get("lr") is not None]
    plt.figure(figsize=(10, 5.5))
    plt.step(
        [row["global_epoch"] for row in data],
        [row["lr"] for row in data],
        where="post",
        linewidth=2,
        color="tab:purple",
        label="Learning rate",
    )
    plt.title("Learning Rate Schedule")
    plt.xlabel("Global epoch")
    plt.ylabel("Learning rate")
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_current_figure("learning_rate.png")


def plot_run_segments(rows):
    plt.figure(figsize=(11, 5.8))
    run_ids = sorted({row["run_id"] for row in rows})
    for run_id in run_ids:
        run_rows = [row for row in rows if row["run_id"] == run_id and row.get("val_loss") is not None]
        if not run_rows:
            continue
        plt.plot(
            [row["global_epoch"] for row in run_rows],
            [row["val_loss"] for row in run_rows],
            marker="o",
            linewidth=1.8,
            label=f"Run {run_id}",
        )

    for run_id in run_ids[1:]:
        first = next((row for row in rows if row["run_id"] == run_id), None)
        if first:
            plt.axvline(first["global_epoch"], linestyle="--", linewidth=1, color="gray", alpha=0.5)

    plt.title("Validation Loss by Training Run")
    plt.xlabel("Global epoch")
    plt.ylabel("Validation loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_current_figure("run_segments_loss.png")


def collect_epoch_time(audit_records):
    rows = []
    for record in audit_records:
        if record.get("event") != "val_end":
            continue
        rows.append(
            {
                "time": record.get("time"),
                "epoch": record.get("epoch"),
                "val_elapsed_sec": record.get("elapsed_sec"),
                "lr": record.get("lr"),
                "val_loss": record.get("val_loss"),
            }
        )
    return rows


def plot_epoch_time(audit_records):
    time_rows = collect_epoch_time(audit_records)
    if not time_rows:
        return

    x = list(range(1, len(time_rows) + 1))
    y = [row["val_elapsed_sec"] for row in time_rows]

    plt.figure(figsize=(11, 5.8))
    plt.bar(x, y, color="tab:orange", label="Validation elapsed seconds")
    plt.title("Validation Time per Completed Epoch")
    plt.xlabel("Completed validation event")
    plt.ylabel("Seconds")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    save_current_figure("epoch_time.png")


def last_training_position(audit_records):
    train_records = [
        record
        for record in audit_records
        if record.get("script") == "train_crack.py" and record.get("event") == "train_progress"
    ]
    if not train_records:
        return "Unknown"
    last = train_records[-1]
    return (
        f"epoch {last.get('epoch')}, step {last.get('step')}/{last.get('total_steps')}, "
        f"{last.get('percent')}%"
    )


def plot_training_summary(rows, audit_records):
    best_rows = [row for row in rows if row.get("val_loss") is not None]
    best = min(best_rows, key=lambda row: row["val_loss"]) if best_rows else None
    last_position = last_training_position(audit_records)

    summary = [
        ["Train images", "1896"],
        ["Validation images", "348"],
        ["Test images", "1124"],
        ["FLOPs", "38.9 GMac"],
        ["Parameters", "22.88 M"],
        ["Best checkpoint", "checkpoints/weights_crack500.model"],
        ["Best validation loss", f"{best['val_loss']:.6f}" if best else "Unknown"],
        ["Best global epoch", str(best["global_epoch"]) if best else "Unknown"],
        ["Last logged position", last_position],
    ]

    plt.figure(figsize=(10, 4.8))
    plt.axis("off")
    table = plt.table(cellText=summary, colLabels=["Item", "Value"], loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)
    plt.title("Training Summary")
    save_current_figure("training_summary.png")


def main():
    if not LOSS_LOG.exists():
        raise FileNotFoundError(f"Missing loss log: {LOSS_LOG}")

    runs = parse_loss_log(LOSS_LOG)
    audit_records = parse_audit_log(AUDIT_LOG)
    rows = build_curve_rows(runs)

    if not rows:
        raise RuntimeError("No training curve records were parsed from loss_log.txt")

    write_csv(rows, CSV_PATH)
    plot_loss_curves(rows)
    plot_best_val_loss(rows)
    plot_learning_rate(rows)
    plot_run_segments(rows)
    plot_epoch_time(audit_records)
    plot_training_summary(rows, audit_records)

    print(f"Saved CSV: {CSV_PATH}")
    print(f"Saved figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
