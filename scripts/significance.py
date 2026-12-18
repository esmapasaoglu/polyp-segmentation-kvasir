"""İki modelin test sonuçlarını aynı görüntüler üzerinde eşleştirilmiş olarak karşılaştırır.

- Eşleştirilmiş bootstrap ile Dice farkının %95 güven aralığı
- Wilcoxon işaretli sıralar testi
- Polip boyutuna göre (küçük: alan < %5) ayrıştırılmış Dice

Kullanım:
    python scripts/significance.py --a results/unet_r34_cpu --b results/unetpp_r34_cpu --out results/significance.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from polypseg.data import load_mask  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="Birinci modelin sonuç klasörü (per_image.csv)")
    parser.add_argument("--b", required=True, help="İkinci modelin sonuç klasörü")
    parser.add_argument("--data-root", default="data/Kvasir-SEG")
    parser.add_argument("--small-area", type=float, default=0.05)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--out", default="results/significance.json")
    args = parser.parse_args()

    a = pd.read_csv(Path(args.a) / "per_image.csv").set_index("id")
    b = pd.read_csv(Path(args.b) / "per_image.csv").set_index("id").loc[a.index]
    diff = (b.dice - a.dice).to_numpy()
    rng = np.random.default_rng(0)
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(args.n_boot)]
    area = pd.Series({i: load_mask(Path(args.data_root) / "masks" / f"{i}.jpg").mean() for i in a.index})
    small = area < args.small_area

    def by_size(df: pd.DataFrame) -> dict:
        return {"small_n": int(small.sum()), "small_dice": round(float(df.dice[small].mean()), 4),
                "large_n": int((~small).sum()), "large_dice": round(float(df.dice[~small].mean()), 4),
                "median_dice": round(float(df.dice.median()), 4), "dice_below_0.5": int((df.dice < 0.5).sum())}

    result = {
        "a": Path(args.a).name,
        "b": Path(args.b).name,
        "mean_dice_diff_b_minus_a": round(float(diff.mean()), 4),
        "bootstrap_ci95": [round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])],
        "wilcoxon_p": round(float(wilcoxon(a.dice, b.dice).pvalue), 4),
        "b_better_on": int((diff > 0).sum()),
        "n": len(diff),
        "by_size": {Path(args.a).name: by_size(a), Path(args.b).name: by_size(b)},
    }
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
