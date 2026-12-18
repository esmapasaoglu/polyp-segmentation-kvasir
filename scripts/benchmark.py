"""Çıkarım hızını (gecikme ve FPS) ve model boyutunu ölçer.

Örnek:
    python scripts/benchmark.py --checkpoint runs/unet_r34/best.pth --runs 50
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from polypseg.engine import load_checkpoint  # noqa: E402
from polypseg.utils import count_parameters, get_device  # noqa: E402


@torch.no_grad()
def benchmark(model: torch.nn.Module, size: int, device: torch.device, runs: int, warmup: int = 5) -> dict[str, float]:
    x = torch.randn(1, 3, size, size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    times.sort()
    median = times[len(times) // 2]
    return {"latency_ms_median": round(median * 1000, 2), "fps": round(1 / median, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--out", default=None, help="Sonucu yazacağı JSON dosyası")
    args = parser.parse_args()

    device = get_device()
    model, cfg = load_checkpoint(args.checkpoint, device)
    result = {
        "model": f"{cfg.model.arch} / {cfg.model.encoder}",
        "params_millions": round(count_parameters(model) / 1e6, 2),
        "input": f"1x3x{cfg.data.image_size}x{cfg.data.image_size}",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({platform.processor() or platform.machine()}, {torch.get_num_threads()} iş parçacığı)",
        **benchmark(model, cfg.data.image_size, device, args.runs),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
