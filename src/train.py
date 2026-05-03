"""Módulo 5 — Treino do U-Net.

Treina o U-Net em `Flood Area Segmentation` durante N épocas.
Em cada época calcula loss média e IoU médio em treino e teste,
escreve uma linha em `results/metrics/training_log.csv` e guarda
o melhor modelo (por IoU de teste) em `results/checkpoints/best.pt`.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from check_setup import pick_device
from dataset import FloodDataset
from metrics import binary_iou
from model import UNet, count_parameters
from split import load_split

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "Image"
MASK_DIR = ROOT / "data" / "Mask"
METRICS_PATH = ROOT / "results" / "metrics" / "training_log.csv"
BEST_CKPT = ROOT / "results" / "checkpoints" / "best.pt"
LAST_CKPT = ROOT / "results" / "checkpoints" / "last.pt"

SEED = 42


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--size", type=int, default=256)
    return p.parse_args()


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "",
) -> tuple[float, float]:
    """Corre uma época. Se `optimizer` é None, faz só avaliação."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_iou = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc=desc, leave=False)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = loss_fn(logits, masks)
            iou = binary_iou(logits.detach(), masks)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        total_iou += iou.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}", iou=f"{iou.item():.4f}")

    return total_loss / n_batches, total_iou / n_batches


def main() -> None:
    args = parse_args()
    torch.manual_seed(SEED)

    device = pick_device()
    print(f"Dispositivo: {device}")
    print(f"Hyperparams: epochs={args.epochs}, batch_size={args.batch_size}, "
          f"lr={args.lr}, size={args.size}")

    split = load_split()
    train_ds = FloodDataset(IMG_DIR, MASK_DIR, image_ids=split["train"], size=args.size)
    test_ds = FloodDataset(IMG_DIR, MASK_DIR, image_ids=split["test"], size=args.size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=0, pin_memory=False)
    print(f"Treino: {len(train_ds)} imagens | Teste: {len(test_ds)} imagens")

    model = UNet(in_channels=3, out_channels=1).to(device)
    print(f"U-Net: {count_parameters(model):,} parâmetros treináveis")

    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BEST_CKPT.parent.mkdir(parents=True, exist_ok=True)

    with METRICS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "test_loss",
                         "train_iou", "test_iou", "epoch_seconds"])

        best_test_iou = -1.0
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            train_loss, train_iou = run_epoch(
                model, train_loader, loss_fn, device, optimizer,
                desc=f"Epoch {epoch:>3}/{args.epochs} [train]"
            )
            test_loss, test_iou = run_epoch(
                model, test_loader, loss_fn, device, optimizer=None,
                desc=f"Epoch {epoch:>3}/{args.epochs} [test ]"
            )
            dt = time.time() - t0

            writer.writerow([epoch, f"{train_loss:.6f}", f"{test_loss:.6f}",
                             f"{train_iou:.6f}", f"{test_iou:.6f}", f"{dt:.2f}"])
            f.flush()

            tag = ""
            if test_iou > best_test_iou:
                best_test_iou = test_iou
                torch.save({"epoch": epoch, "model_state": model.state_dict(),
                            "test_iou": test_iou}, BEST_CKPT)
                tag = " ← novo melhor"

            print(f"Epoch {epoch:>3}/{args.epochs} | "
                  f"train_loss={train_loss:.4f} test_loss={test_loss:.4f} | "
                  f"train_iou={train_iou:.4f} test_iou={test_iou:.4f} | "
                  f"{dt:.1f}s{tag}")

    torch.save({"epoch": args.epochs, "model_state": model.state_dict(),
                "test_iou": test_iou}, LAST_CKPT)

    print("\n" + "=" * 60)
    print(f"Treino terminado. Melhor IoU em teste: {best_test_iou:.4f}")
    print(f"Métricas: {METRICS_PATH.relative_to(ROOT)}")
    print(f"Melhor checkpoint: {BEST_CKPT.relative_to(ROOT)}")
    print(f"Último checkpoint: {LAST_CKPT.relative_to(ROOT)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
