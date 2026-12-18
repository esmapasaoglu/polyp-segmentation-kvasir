from pathlib import Path

import cv2
import numpy as np
import pytest

from polypseg.data import KvasirSegDataset, build_transforms, list_ids, make_splits, read_split, write_splits


@pytest.fixture()
def fake_dataset(tmp_path: Path) -> Path:
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    rng = np.random.default_rng(0)
    for i in range(10):
        image = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
        mask = np.zeros((60, 80), dtype=np.uint8)
        mask[10:30, 20:50] = 255
        cv2.imwrite(str(tmp_path / "images" / f"s{i}.jpg"), image)
        cv2.imwrite(str(tmp_path / "masks" / f"s{i}.jpg"), mask)
    cv2.imwrite(str(tmp_path / "images" / "no_mask.jpg"), image)  # maskesi olmayan örnek atlanmalı
    return tmp_path


def test_list_ids_requires_both_files(fake_dataset: Path) -> None:
    ids = list_ids(fake_dataset)
    assert len(ids) == 10 and "no_mask" not in ids


def test_splits_are_disjoint_and_deterministic(fake_dataset: Path, tmp_path: Path) -> None:
    ids = list_ids(fake_dataset)
    a, b = make_splits(ids, seed=1), make_splits(ids, seed=1)
    assert a == b
    assert sum(len(v) for v in a.values()) == len(ids)
    assert not set(a["train"]) & set(a["test"])
    write_splits(a, tmp_path / "splits")
    assert read_split(tmp_path / "splits", "train") == a["train"]


@pytest.mark.parametrize("train", [True, False])
def test_dataset_shapes_and_binary_mask(fake_dataset: Path, train: bool) -> None:
    ds = KvasirSegDataset(fake_dataset, list_ids(fake_dataset), build_transforms(64, train=train))
    image, mask, sample_id = ds[0]
    assert image.shape == (3, 64, 64) and mask.shape == (1, 64, 64)
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    assert isinstance(sample_id, str)
