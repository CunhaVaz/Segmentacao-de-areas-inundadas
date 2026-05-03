"""Módulo 3 — Verificação do split treino/teste e DataLoader.

Carrega o split persistido, instancia FloodDataset + DataLoader para
treino e teste, e guarda uma figura com o primeiro batch de cada conjunto.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import FloodDataset, denormalize
from split import load_split, make_split, save_split

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "Image"
MASK_DIR = ROOT / "data" / "Mask"
FIG_DIR = ROOT / "results" / "figures"
SPLIT_PATH = ROOT / "data" / "split.json"

BATCH_SIZE = 8


def _flood_ratio(dataset: FloodDataset) -> float:
    """Fracção média de pixels inundados ao longo de todo o conjunto."""
    total = 0.0
    for i in range(len(dataset)):
        _, m = dataset[i]
        total += m.mean().item()
    return total / len(dataset)


def _plot_batch(images: torch.Tensor, masks: torch.Tensor, out_path: Path, title: str) -> None:
    n = images.shape[0]
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 5))
    for i in range(n):
        img_show = denormalize(images[i]).permute(1, 2, 0).numpy()
        mask_show = masks[i].squeeze(0).numpy()
        axes[0, i].imshow(img_show)
        axes[0, i].axis("off")
        axes[1, i].imshow(mask_show, cmap="gray", vmin=0, vmax=1)
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Imagem", fontsize=10)
    axes[1, 0].set_ylabel("Máscara", fontsize=10)
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("=" * 60)
    print("Módulo 3 — Verificação do split + DataLoader")
    print("=" * 60)

    if not SPLIT_PATH.exists():
        print("Split inexistente — a gerar...")
        save_split(make_split())
    split = load_split()

    train_ds = FloodDataset(IMG_DIR, MASK_DIR, image_ids=split["train"], size=256)
    test_ds = FloodDataset(IMG_DIR, MASK_DIR, image_ids=split["test"], size=256)
    print(f"Treino: {len(train_ds)} imagens | Teste: {len(test_ds)} imagens")

    # Verifica que a distribuição da classe positiva é semelhante entre conjuntos
    train_ratio = _flood_ratio(train_ds)
    test_ratio = _flood_ratio(test_ds)
    print(f"% pixels inundados — treino: {train_ratio*100:.2f}% | teste: {test_ratio*100:.2f}%")

    # DataLoaders. num_workers=0 para evitar problemas com fork em macOS/MPS.
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=False)
    print(f"Train batches: {len(train_loader)} | Test batches: {len(test_loader)} "
          f"(batch_size={BATCH_SIZE})")

    # Inspeccionar o primeiro batch
    images, masks = next(iter(train_loader))
    print(f"Batch shape -> imagens: {tuple(images.shape)}, máscaras: {tuple(masks.shape)}")
    print(f"Imagens dtype={images.dtype} | Máscaras dtype={masks.dtype} "
          f"valores únicos={torch.unique(masks).tolist()}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _plot_batch(images, masks,
                FIG_DIR / "batch_train.png",
                f"Batch de treino (n={BATCH_SIZE})")
    test_images, test_masks = next(iter(test_loader))
    _plot_batch(test_images, test_masks,
                FIG_DIR / "batch_test.png",
                f"Batch de teste (n={BATCH_SIZE})")
    print(f"Figuras: results/figures/batch_train.png e batch_test.png")

    print("=" * 60)
    print("Split + DataLoader OK ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
