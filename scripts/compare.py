"""Birden fazla deneyin test metriklerini tabloya, eğitim eğrilerini tek grafiğe döker.

Örnek:
    python scripts/compare.py --runs unet_r34 unetpp_r34 --runs-dir runs --results-dir results --out docs/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for run in args.runs:
        history = pd.read_csv(Path(args.runs_dir) / run / "history.csv")
        axes[0].plot(history.epoch, history.train_loss, label=f"{run} (eğitim)")
        axes[0].plot(history.epoch, history.val_loss, "--", label=f"{run} (doğrulama)")
        axes[1].plot(history.epoch, history.val_dice, marker="o", ms=3, label=run)

        metrics = json.loads((Path(args.results_dir) / run / "metrics.json").read_text(encoding="utf-8"))
        bench_path = Path(args.results_dir) / run / "benchmark.json"
        bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else {}
        full = metrics["original_resolution"]
        rows.append({
            "Deney": run,
            "Model": metrics["model"],
            "Dice": full["dice"],
            "IoU": full["iou"],
            "Precision": full["precision"],
            "Recall": full["recall"],
            "Parametre (M)": bench.get("params_millions"),
            "Gecikme (ms)": bench.get("latency_ms_median"),
            "FPS": bench.get("fps"),
            "Eğitim süresi (dk)": round(history.seconds.sum() / 60),
        })
    axes[0].set(title="Kayıp (Dice + BCE)", xlabel="Epoch")
    axes[1].set(title="Doğrulama Dice", xlabel="Epoch")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=110)
    plt.close(fig)

    table = pd.DataFrame(rows)
    table.to_csv(Path(args.results_dir) / "comparison.csv", index=False)
    print(table.to_markdown(index=False, floatfmt=".4f"))


if __name__ == "__main__":
    main()
