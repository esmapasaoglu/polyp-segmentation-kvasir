"""Temiz val/test ve bozulmuş test görüntüleri için TTA logitlerini önbelleğe yazar.

Kullanım: python scripts/reliability/run_inference.py --config configs/reliability.yaml
Kesilirse yeniden çalıştırın; tamamlanan dosyalar atlanır.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from segtrust.corruptions import CORRUPTIONS  # noqa: E402
from segtrust.data import load_pair, read_split  # noqa: E402
from segtrust.inference import load_model, tta_logits  # noqa: E402


def corrupt(image: np.ndarray, image_id: str, name: str, severity: int, seed: int) -> np.ndarray:
    """Rastgelelik görüntü kimliğine bağlıdır: her model aynı bozulmayı görür."""
    rng = np.random.default_rng([seed, zlib.crc32(f"{image_id}/{name}/{severity}".encode())])
    return CORRUPTIONS[name](image, severity, rng)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/reliability.yaml")
    parser.add_argument("--batch-size", type=int, default=5)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    torch.set_num_threads(os.cpu_count() or 4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Path(cfg["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)

    pairs = {s: [(i, *load_pair(cfg["data_root"], i, cfg["image_size"])) for i in read_split(Path(cfg["split_dir"]) / f"{s}.txt")]
             for s in ("val", "test")}
    for split, items in pairs.items():
        np.save(cache / f"{split}_masks.npy", np.stack([m for _, _, m in items]))
    conditions = [("val", "clean", 0), ("test", "clean", 0)]
    conditions += [("test", c, s) for c in cfg["corruptions"] for s in cfg["severities"]]

    for name, path in cfg["checkpoints"].items():
        model = load_model(path, device)
        for split, corruption, severity in conditions:
            out = cache / f"{split}_{corruption}_{severity}_{name}.npy"
            if out.exists():
                continue
            t0 = time.time()
            images = [im if corruption == "clean" else corrupt(im, i, corruption, severity, cfg["seed"])
                      for i, im, _ in pairs[split]]
            chunks = [tta_logits(model, images[k:k + args.batch_size], device) for k in range(0, len(images), args.batch_size)]
            tmp = out.with_suffix(".tmp.npy")
            np.save(tmp, np.concatenate(chunks).astype(np.float16))
            tmp.replace(out)
            print(f"{out.name}  {time.time() - t0:.0f} sn", flush=True)


if __name__ == "__main__":
    main()
