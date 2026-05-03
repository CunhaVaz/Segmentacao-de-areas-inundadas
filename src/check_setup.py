"""Módulo 1 — Verificação do setup.

Confirma versões, dispositivo de cálculo (MPS/CPU) e integridade do dataset.
"""

from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "Image"
MASK_DIR = DATA_DIR / "Mask"


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    print("=" * 60)
    print("Módulo 1 — Verificação do setup")
    print("=" * 60)

    print(f"PyTorch: {torch.__version__}")
    device = pick_device()
    print(f"Dispositivo selecionado: {device}")

    images = sorted(IMG_DIR.glob("*.jpg"))
    masks = sorted(MASK_DIR.glob("*.png"))
    print(f"Imagens: {len(images)} | Máscaras: {len(masks)}")

    img_ids = {p.stem for p in images}
    mask_ids = {p.stem for p in masks}
    missing_masks = img_ids - mask_ids
    missing_images = mask_ids - img_ids
    print(f"Imagens sem máscara: {len(missing_masks)}")
    print(f"Máscaras sem imagem: {len(missing_images)}")

    sample_img = Image.open(images[0])
    sample_mask = Image.open(masks[0])
    print(f"Exemplo imagem: {images[0].name} | size={sample_img.size} mode={sample_img.mode}")
    print(f"Exemplo máscara: {masks[0].name} | size={sample_mask.size} mode={sample_mask.mode}")

    x = torch.randn(1, 3, 256, 256, device=device)
    print(f"Tensor de teste em {device}: shape={tuple(x.shape)} dtype={x.dtype}")

    print("=" * 60)
    print("Setup OK ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
