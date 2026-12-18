"""Kvasir-SEG'i indirir, açar ve sabit train/val/test bölünmesini oluşturur.

Kullanım:
    python scripts/download_data.py --out data
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from polypseg.data import list_ids, make_splits, write_splits  # noqa: E402

URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data", help="Verinin açılacağı klasör")
    parser.add_argument("--split-dir", default="splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-split", action="store_true", help="Mevcut split dosyalarının üzerine yaz")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = out / "Kvasir-SEG"
    if not (root / "images").exists():
        archive = out / "kvasir-seg.zip"
        if not archive.exists():
            print(f"İndiriliyor: {URL} (~46 MB)")
            urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(out)
    ids = list_ids(root)
    print(f"{len(ids)} görüntü-maske çifti bulundu: {root}")

    split_dir = Path(args.split_dir)
    if (split_dir / "train.txt").exists() and not args.force_split:
        print(f"Mevcut bölünme kullanılıyor: {split_dir} (yeniden oluşturmak için --force-split)")
        return
    splits = make_splits(ids, seed=args.seed)
    write_splits(splits, split_dir)
    print({k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
