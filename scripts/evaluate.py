"""Eğitilmiş modeli test (veya val) bölümünde değerlendirir; metrikleri JSON, görüntü başına skorları CSV,
en iyi/en kötü örnekleri görsel olarak kaydeder.

Örnek:
    python scripts/evaluate.py --checkpoint runs/unet_r34/best.pth --split test --out results/unet_r34
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from polypseg.data import load_image, load_mask  # noqa: E402
from polypseg.engine import evaluate, load_checkpoint, make_loader  # noqa: E402
from polypseg.utils import get_device  # noqa: E402
from polypseg.visualize import prediction_grid  # noqa: E402


@torch.no_grad()
def predict_full_res(model: torch.nn.Module, image: np.ndarray, size: int, device: torch.device) -> np.ndarray:
    """Görüntüyü model boyutunda çalıştırıp olasılığı orijinal çözünürlüğe geri ölçekler."""
    from polypseg.data import build_transforms

    tensor = build_transforms(size, train=False)(image=image)["image"].transpose(2, 0, 1)
    logits = model(torch.from_numpy(tensor).unsqueeze(0).float().to(device))
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    return cv2.resize(prob, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-root", default=None, help="Yapılandırmadaki veri yolunu ezer")
    parser.add_argument("--num-examples", type=int, default=4)
    args = parser.parse_args()

    device = get_device()
    model, cfg = load_checkpoint(args.checkpoint, device)
    if args.data_root:
        cfg.data.root = args.data_root
    cfg.data.num_workers = 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1) Model çözünürlüğünde (eğitimdeki gibi) metrikler
    loader = make_loader(cfg, args.split, shuffle=False, train_aug=False)
    summary, tracker = evaluate(model, loader, device, cfg.train.threshold)

    # 2) Orijinal çözünürlükte metrikler (klinik olarak anlamlı olan)
    from polypseg.metrics import MetricTracker

    full = MetricTracker()
    cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sample_id in tracker.ids:
        image = load_image(Path(cfg.data.root) / "images" / f"{sample_id}.jpg")
        target = load_mask(Path(cfg.data.root) / "masks" / f"{sample_id}.jpg")
        pred = (predict_full_res(model, image, cfg.data.image_size, device) > cfg.train.threshold).astype(np.uint8)
        full.update(torch.from_numpy(pred)[None, None], torch.from_numpy(target)[None, None], [sample_id])
        cache[sample_id] = (image, target, pred)

    result = {
        "model": f"{cfg.model.arch} / {cfg.model.encoder}",
        "split": args.split,
        "num_images": len(tracker.ids),
        "model_resolution": {k: round(v, 4) for k, v in summary.items()},
        "original_resolution": {k: round(v, 4) for k, v in full.mean().items()},
        "original_resolution_std": {k: round(v, 4) for k, v in full.std().items()},
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    frame = pd.DataFrame({"id": full.ids, **{k: v for k, v in full.scores.items()}})
    frame.to_csv(out / "per_image.csv", index=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))

    # 3) En iyi ve en kötü örnekler
    ranked = frame.sort_values("dice")
    k = args.num_examples

    def rows(ids: list[str]) -> list[dict]:
        out_rows = []
        for sample_id in ids:
            image, target, pred = cache[sample_id]
            dice = float(frame.loc[frame.id == sample_id, "dice"].iloc[0])
            out_rows.append({"image": image, "target": target, "pred": pred, "dice": dice, "id": sample_id})
        return out_rows

    prediction_grid(rows(ranked.id.tail(k).tolist()[::-1]), out / "best_examples.png", f"{result['model']} · en iyi tahminler")
    prediction_grid(rows(ranked.id.head(k).tolist()), out / "worst_examples.png", f"{result['model']} · en zor örnekler")


if __name__ == "__main__":
    main()
