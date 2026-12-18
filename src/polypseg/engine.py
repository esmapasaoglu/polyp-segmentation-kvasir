"""Eğitim ve değerlendirme döngüleri."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config
from .data import KvasirSegDataset, build_transforms, read_split
from .losses import DiceBCELoss
from .metrics import MetricTracker
from .models import build_model, param_groups
from .utils import count_parameters, get_device, seed_everything, use_all_cpu_threads


def make_loader(cfg: Config, split: str, shuffle: bool, train_aug: bool) -> DataLoader:
    ids = read_split(cfg.data.split_dir, split)
    dataset = KvasirSegDataset(cfg.data.root, ids, build_transforms(cfg.data.image_size, train=train_aug))
    generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=shuffle,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle and len(dataset) > cfg.train.batch_size,
        generator=generator,
        persistent_workers=cfg.data.num_workers > 0,
    )


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    criterion: torch.nn.Module | None = None,
) -> tuple[dict[str, float], MetricTracker]:
    model.eval()
    tracker = MetricTracker()
    total_loss, n = 0.0, 0
    for images, masks, ids in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        if criterion is not None:
            total_loss += criterion(logits, masks).item() * images.size(0)
            n += images.size(0)
        tracker.update(torch.sigmoid(logits) > threshold, masks > 0.5, list(ids))
    summary = tracker.mean()
    if criterion is not None and n:
        summary["loss"] = total_loss / n
    return summary, tracker


def train(cfg: Config) -> dict[str, float]:
    """Modeli eğitir; doğrulama Dice'ı en iyi olan ağırlıkları `runs/<name>/best.pth` olarak kaydeder."""
    seed_everything(cfg.seed)
    use_all_cpu_threads()
    device = get_device()
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    train_loader = make_loader(cfg, "train", shuffle=True, train_aug=True)
    val_loader = make_loader(cfg, "val", shuffle=False, train_aug=False)

    model = build_model(cfg.model).to(device)
    print(f"[{cfg.name}] {cfg.model.arch}/{cfg.model.encoder} | {count_parameters(model) / 1e6:.1f}M parametre | cihaz: {device}")

    criterion = DiceBCELoss(cfg.train.dice_weight)
    optimizer = torch.optim.AdamW(
        param_groups(model, cfg.train.lr, cfg.train.encoder_lr), weight_decay=cfg.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs, eta_min=1e-6)
    use_amp = cfg.train.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history_path = run_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_dice", "val_iou", "lr", "seconds"])

    best_dice, best_epoch, patience = -1.0, 0, 0
    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        start, running, seen = time.time(), 0.0, 0
        for images, masks, _ in tqdm(train_loader, desc=f"epoch {epoch}/{cfg.train.epochs}", leave=False):
            images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(images), masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * images.size(0)
            seen += images.size(0)
        scheduler.step()

        val, _ = evaluate(model, val_loader, device, cfg.train.threshold, criterion)
        seconds = time.time() - start
        lr = optimizer.param_groups[1]["lr"]
        with history_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [epoch, f"{running / seen:.4f}", f"{val['loss']:.4f}", f"{val['dice']:.4f}", f"{val['iou']:.4f}", f"{lr:.2e}", f"{seconds:.0f}"]
            )
        improved = val["dice"] > best_dice
        print(
            f"epoch {epoch:3d} | train {running / seen:.4f} | val loss {val['loss']:.4f} "
            f"dice {val['dice']:.4f} iou {val['iou']:.4f} | {seconds:.0f}s{' *' if improved else ''}",
            flush=True,
        )
        if improved:
            best_dice, best_epoch, patience = val["dice"], epoch, 0
            torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "epoch": epoch}, run_dir / "best.pth")
        else:
            patience += 1
            if patience >= cfg.train.early_stop_patience:
                print(f"Erken durdurma: {cfg.train.early_stop_patience} epoch boyunca iyileşme yok.")
                break

    summary = {"best_val_dice": best_dice, "best_epoch": best_epoch}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[torch.nn.Module, Config]:
    """Kaydedilmiş modeli ve onu üreten yapılandırmayı yükler."""
    from .config import DataConfig, ModelConfig, TrainConfig

    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    raw = ckpt["config"]
    cfg = Config(
        name=raw["name"],
        seed=raw["seed"],
        output_dir=raw["output_dir"],
        data=DataConfig(**raw["data"]),
        model=ModelConfig(**{**raw["model"], "encoder_weights": None}),
        train=TrainConfig(**raw["train"]),
    )
    model = build_model(cfg.model)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg
