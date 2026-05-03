"""Módulo 2 — Verificação do FloodDataset.

Carrega o dataset, mostra estatísticas e guarda uma figura com 4 amostras
(imagem original + máscara) em `results/figures/dataset_samples.png`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import FloodDataset, denormalize

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "Image"
MASK_DIR = ROOT / "data" / "Mask"
FIG_DIR = ROOT / "results" / "figures"


def main() -> None:
    print("=" * 60)
    print("Módulo 2 — Verificação do FloodDataset")
    print("=" * 60)

    dataset = FloodDataset(IMG_DIR, MASK_DIR, size=256)
    print(f"Tamanho do dataset: {len(dataset)} pares")

    # Inspecciona o primeiro item
    image, mask = dataset[0]
    print(f"Imagem  -> shape={tuple(image.shape)} dtype={image.dtype} "
          f"min={image.min():.3f} max={image.max():.3f}")
    print(f"Máscara -> shape={tuple(mask.shape)} dtype={mask.dtype} "
          f"valores únicos={torch.unique(mask).tolist()}")

    # Estatísticas globais da máscara: % média de pixels inundados
    flooded_ratios = []
    for i in range(len(dataset)):
        _, m = dataset[i]
        flooded_ratios.append(m.mean().item())
    arr = np.array(flooded_ratios)
    print(f"\nFracção de pixels inundados por imagem:")
    print(f"  média : {arr.mean()*100:.2f}%")
    print(f"  mediana: {np.median(arr)*100:.2f}%")
    print(f"  min/max: {arr.min()*100:.2f}% / {arr.max()*100:.2f}%")

    # Figura com 4 exemplos
    indices = [0, 50, 150, 250]
    fig, axes = plt.subplots(len(indices), 2, figsize=(8, 12))
    for row, idx in enumerate(indices):
        img_t, mask_t = dataset[idx]
        img_show = denormalize(img_t).permute(1, 2, 0).numpy()
        mask_show = mask_t.squeeze(0).numpy()

        axes[row, 0].imshow(img_show)
        axes[row, 0].set_title(f"Imagem #{dataset.get_id(idx)}")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(mask_show, cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title(f"Máscara #{dataset.get_id(idx)} "
                                f"({mask_show.mean()*100:.1f}% inundado)")
        axes[row, 1].axis("off")

    fig.suptitle("FloodDataset — amostras (imagem + máscara)", fontsize=14)
    plt.tight_layout()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "dataset_samples.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigura guardada em: {out_path.relative_to(ROOT)}")
    print("=" * 60)
    print("FloodDataset OK ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
