"""Bir yapılandırma dosyasıyla model eğitir.

Örnek:
    python scripts/train.py --config configs/unet_r34.yaml
    python scripts/train.py --config configs/unetpp_r34.yaml --set train.epochs=60 train.batch_size=16
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from polypseg.config import load_config  # noqa: E402
from polypseg.engine import train  # noqa: E402


def parse_overrides(pairs: list[str]) -> dict:
    overrides = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        overrides[key] = yaml.safe_load(value)
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="Noktalı anahtarla ayar ezme, örn. train.epochs=10")
    args = parser.parse_args()
    cfg = load_config(args.config, parse_overrides(args.set))
    print(train(cfg))


if __name__ == "__main__":
    main()
