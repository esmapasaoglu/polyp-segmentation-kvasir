"""Önbellekteki logitlerden tüm tabloları (results/) ve grafikleri (docs/figures/) üretir.

Sıcaklık ve ret eşikleri yalnızca doğrulama kümesinde seçilir; test kümesi sadece raporlama içindir.

Kullanım: python scripts/reliability/analyze.py --config configs/reliability.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from segtrust import calibration as cal  # noqa: E402
from segtrust import selective as sel  # noqa: E402
from segtrust import uncertainty as unc  # noqa: E402
from segtrust.data import load_pair, read_split  # noqa: E402

LABELS = {
    "entropy": "Ortalama entropi", "norm_entropy": "Alana göre entropi", "expected_dice": "1 − beklenen Dice",
    "tta": "TTA uyuşmazlığı", "ensemble": "Topluluk uyuşmazlığı", "tta_ensemble": "TTA + topluluk",
}
CORR_TR = {"clean": "temiz", "motion_blur": "hareket bulanıklığı", "low_light": "düşük ışık",
           "gaussian_noise": "gürültü", "specular": "parlama"}


class Cache:
    def __init__(self, cfg: dict) -> None:
        self.dir, self.names = Path(cfg["cache_dir"]), list(cfg["checkpoints"])

    def masks(self, split: str) -> np.ndarray:
        return np.load(self.dir / f"{split}_masks.npy")

    def probs(self, split: str, corruption: str = "clean", severity: int = 0) -> np.ndarray:
        """(model, N, görünüm, H, W) olasılıkları."""
        return np.stack([expit(np.load(self.dir / f"{split}_{corruption}_{severity}_{n}.npy").astype(np.float32))
                         for n in self.names])


def predictors(p: np.ndarray) -> dict[str, np.ndarray]:
    return {"U-Net": p[0, :, 0], "U-Net++": p[1, :, 0], "U-Net + TTA": p[0].mean(1),
            "Topluluk": p[:, :, 0].mean(0), "Topluluk + TTA": p.mean((0, 2))}


def scores(p: np.ndarray) -> pd.DataFrame:
    """Dağıtılan tahmin tek U-Net'tir; skorlar o tahmine ne kadar güvenileceğini ölçer."""
    rows = []
    for i in range(p.shape[1]):
        base = p[0, i, 0]
        rows.append({
            "entropy": unc.mean_entropy(base), "norm_entropy": unc.normalized_entropy(base),
            "expected_dice": unc.expected_dice_loss(base), "tta": unc.disagreement(p[0, i]),
            "ensemble": unc.disagreement(p[:, i, 0]), "tta_ensemble": unc.disagreement(p[:, i].reshape(-1, *base.shape)),
        })
    return pd.DataFrame(rows)


def dices(prob: np.ndarray, masks: np.ndarray) -> np.ndarray:
    return np.array([unc.dice((q > 0.5).astype(np.float32), m.astype(np.float32)) for q, m in zip(prob, masks)])


def calibration_study(cache: Cache, figures: Path) -> pd.DataFrame:
    val_m, test_m = cache.masks("val"), cache.masks("test")
    val, test = predictors(cache.probs("val")), predictors(cache.probs("test"))
    band = np.stack([cal.boundary_band(m) for m in test_m])
    rows, curves = [], {}
    for name in test:
        t = cal.fit_temperature(val[name], val_m)
        for scaled, q in ((False, test[name]), (True, cal.apply_temperature(test[name], t))):
            rows.append({"method": name, "temperature_scaled": scaled, "temperature": round(t, 3) if scaled else 1.0,
                         "dice": dices(q, test_m).mean(), "ece": cal.ece(q, test_m), "boundary_ece": cal.ece(q[band], test_m[band]),
                         "nll": cal.nll(q, test_m), "brier": cal.brier(q, test_m)})
            curves[name, scaled] = cal.reliability(q, test_m)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, name in zip(axes, ("U-Net", "Topluluk + TTA")):
        ax.plot([0, 1], [0, 1], "--", color="#888", lw=1, label="kusursuz kalibrasyon")
        for scaled, color, label in ((False, "#d1495b", "ham"), (True, "#2a788e", "sıcaklık ölçekli")):
            c = curves[name, scaled]
            keep = c["count"] > 0
            ax.plot(c["confidence"][keep], c["frequency"][keep], "o-", color=color, lw=2, ms=5, label=label)
        ax.set(title=name, xlabel="Tahmin edilen polip olasılığı", xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Gözlenen polip oranı")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "reliability.png", dpi=130)
    plt.close(fig)
    return pd.DataFrame(rows)


def failure_study(s: pd.DataFrame, d: np.ndarray, fail_below: float, figures: Path) -> pd.DataFrame:
    risk, fail, n = 1 - d, d < fail_below, len(d)
    rows = []
    for name in LABELS:
        u = s[name].to_numpy()
        lo, hi = sel.bootstrap_ci(lambda i: sel.auroc(fail[i], u[i]), n)
        glo, ghi = sel.bootstrap_ci(lambda i: sel.normalized_aurc_gain(risk[i], u[i]), n)
        cov, r = sel.risk_coverage(risk, u)
        rows.append({"score": name, "failures": int(fail.sum()), "auroc": sel.auroc(fail, u), "auroc_lo": lo, "auroc_hi": hi,
                     "spearman_with_dice": spearmanr(u, d).statistic, "aurc_gain": sel.normalized_aurc_gain(risk, u),
                     "gain_lo": glo, "gain_hi": ghi, "dice_at_80_coverage": 1 - r[int(round(0.8 * n)) - 1]})
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name, color in (("expected_dice", "#2a788e"), ("tta", "#e09f3e"), ("tta_ensemble", "#6a4c93")):
        cov, r = sel.risk_coverage(risk, s[name].to_numpy())
        ax.plot(cov, 1 - r, color=color, lw=2, label=LABELS[name])
    cov, r = sel.risk_coverage(risk, risk)
    ax.plot(cov, 1 - r, "--", color="#444", lw=1.3, label="kusursuz sıralama (üst sınır)")
    ax.axhline(d.mean(), color="#999", lw=1, ls=":", label="rastgele / ret yok")
    ax.set(xlabel="Kapsama (otomatik kabul edilen görüntü oranı)", ylabel="Kabul edilenlerde ortalama Dice", xlim=(0.1, 1))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "risk_coverage.png", dpi=130)
    plt.close(fig)
    return pd.DataFrame(rows)


def shift_study(cache: Cache, cfg: dict, thresholds: dict[str, float], figures: Path) -> pd.DataFrame:
    masks, rows = cache.masks("test"), []
    for c, sev in [("clean", 0)] + [(c, v) for c in cfg["corruptions"] for v in cfg["severities"]]:
        p = cache.probs("test", c, sev)
        d, s = dices(p[0, :, 0], masks), scores(p)
        fail = d < cfg["failure_dice"]
        row = {"corruption": c, "severity": sev, "unet_dice": d.mean(), "ensemble_tta_dice": dices(p.mean((0, 2)), masks).mean(),
               "unet_ece": cal.ece(p[0, :, 0], masks), "failures": int(fail.sum())}
        for name, thr in thresholds.items():
            keep = s[name].to_numpy() <= thr
            row |= {f"{name}_auroc": sel.auroc(fail, s[name].to_numpy()), f"{name}_reject_rate": 1 - keep.mean(),
                    f"{name}_failures_caught": (fail & ~keep).sum() / max(fail.sum(), 1),
                    f"{name}_accepted_dice": d[keep].mean() if keep.any() else np.nan}
        rows.append(row)
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, len(cfg["corruptions"]), figsize=(3.3 * len(cfg["corruptions"]), 3.8), sharey=True)
    for ax, c in zip(axes, cfg["corruptions"]):
        part = pd.concat([df[df.corruption == "clean"], df[df.corruption == c]])
        ax.plot(part.severity, part.unet_dice, "o-", color="#d1495b", lw=2, label="tüm görüntüler")
        ax.plot(part.severity, part.tta_ensemble_accepted_dice, "o-", color="#2a788e", lw=2, label="kabul edilenler")
        ax.plot(part.severity, 1 - part.tta_ensemble_reject_rate, "s:", color="#999", ms=4, label="kapsama")
        ax.set(title=CORR_TR[c], xlabel="şiddet", xticks=[0, 1, 2, 3], ylim=(0, 1))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Dice / kapsama")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "shift.png", dpi=130)
    plt.close(fig)
    return df


def hero(cache: Cache, cfg: dict, s: pd.DataFrame, d: np.ndarray, figures: Path) -> None:
    """Güvenilirlik sırasının %5, %50, %90 ve %100 noktalarındaki görüntüler (elle seçilmedi)."""
    ids, p = read_split(Path(cfg["split_dir"]) / "test.txt"), cache.probs("test")
    order = np.argsort(s["tta_ensemble"].to_numpy(), kind="stable")
    picks = [order[int(q * (len(order) - 1))] for q in (0.05, 0.5, 0.9, 1.0)]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9.4))
    for col, i in enumerate(picks):
        image, mask = load_pair(cfg["data_root"], ids[i], cfg["image_size"])
        maps = p[:, i].reshape(-1, *mask.shape)
        axes[0, col].imshow(image)
        axes[1, col].imshow(image)
        axes[1, col].contour(mask, [0.5], colors="white", linewidths=1.8)
        axes[1, col].contour(p[0, i, 0], [0.5], colors="#00e5ff", linewidths=1.8)
        axes[2, col].imshow(maps.std(0), cmap="inferno", vmin=0, vmax=0.45)
        axes[0, col].set_title(f"belirsizlik {s['tta_ensemble'][i]:.2f}  ·  gerçek Dice {d[i]:.2f}", fontsize=11)
        for ax in axes[:, col]:
            ax.set(xticks=[], yticks=[])
    for row, label in enumerate(("Görüntü", "Uzman (beyaz) / U-Net (camgöbeği)", "8 tahminin standart sapması")):
        axes[row, 0].set_ylabel(label, fontsize=11)
    fig.suptitle("Soldan sağa: en güvenilirden en şüpheliye", fontsize=13)
    fig.tight_layout()
    fig.savefig(figures / "hero.png", dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/reliability.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cache, results, figures = Cache(cfg), Path(cfg["results_dir"]), Path(cfg["figures_dir"])
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    calib = calibration_study(cache, figures)
    val_scores = scores(cache.probs("val"))
    thresholds = {k: float(np.quantile(val_scores[k], cfg["target_coverage"])) for k in ("expected_dice", "tta", "tta_ensemble")}
    p = cache.probs("test")
    s, d = scores(p), dices(p[0, :, 0], cache.masks("test"))
    failure = failure_study(s, d, cfg["failure_dice"], figures)
    hero(cache, cfg, s, d, figures)
    shift = shift_study(cache, cfg, thresholds, figures)

    calib.round(5).to_csv(results / "calibration.csv", index=False)
    failure.round(4).to_csv(results / "failure_detection.csv", index=False)
    shift.round(4).to_csv(results / "shift.csv", index=False)
    s.assign(id=read_split(Path(cfg["split_dir"]) / "test.txt"), dice=d).round(5).to_csv(results / "per_image.csv", index=False)
    (results / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    for df in (calib, failure, shift):
        print(df.round(4).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
