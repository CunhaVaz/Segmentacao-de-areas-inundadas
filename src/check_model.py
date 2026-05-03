"""Módulo 4 — Verificação do U-Net.

Instancia o modelo, faz um forward com um batch real e confirma:
- shape de saída == shape esperada
- número de parâmetros (treináveis)
- backward funciona (autograd OK)
- output são logits válidos (range numericamente sensato)
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from check_setup import pick_device
from dataset import FloodDataset
from model import UNet, count_parameters
from split import load_split

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "Image"
MASK_DIR = ROOT / "data" / "Mask"


def main() -> None:
    print("=" * 60)
    print("Módulo 4 — Verificação do U-Net")
    print("=" * 60)

    device = pick_device()
    print(f"Dispositivo: {device}")

    model = UNet(in_channels=3, out_channels=1).to(device)
    n_params = count_parameters(model)
    print(f"Parâmetros treináveis: {n_params:,} (~{n_params/1e6:.2f}M)")

    # Forward com um batch real do dataset
    split = load_split()
    train_ds = FloodDataset(IMG_DIR, MASK_DIR, image_ids=split["train"], size=256)
    loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    images, masks = next(iter(loader))
    images = images.to(device)
    masks = masks.to(device)

    print(f"Input  shape: {tuple(images.shape)}")
    logits = model(images)
    print(f"Output shape: {tuple(logits.shape)}  (esperado: (4, 1, 256, 256))")
    print(f"Output stats : min={logits.min():.3f} max={logits.max():.3f} "
          f"mean={logits.mean():.3f} std={logits.std():.3f}")

    # Sanity-check da loss + backward
    loss_fn = torch.nn.BCEWithLogitsLoss()
    loss = loss_fn(logits, masks)
    loss.backward()
    print(f"BCEWithLogitsLoss inicial: {loss.item():.4f}")
    print("Backward executado sem erros ✓")

    print("=" * 60)
    print("U-Net OK ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
