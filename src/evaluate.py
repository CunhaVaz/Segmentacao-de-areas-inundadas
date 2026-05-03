"""Módulo 6 — Avaliação e visualização.

- Lê `results/metrics/training_log.csv` e gera os gráficos:
    * loss_curve.png  — loss por época (treino + teste)
    * iou_curve.png   — IoU por época  (treino + teste)
- Carrega o melhor checkpoint (`best.pt`) e gera predictions.png
  com 6 amostras (imagem | máscara verdadeira | predição).
- Imprime as métricas finais agregadas sobre todo o conjunto de teste.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from check_setup import pick_device
from dataset import FloodDataset, denormalize
from metrics import binary_iou
from model import UNet
from split import load_split

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "Image"
MASK_DIR = ROOT / "data" / "Mask"
METRICS_PATH = ROOT / "results" / "metrics" / "training_log.csv"
BEST_CKPT = ROOT / "results" / "checkpoints" / "best.pt"
FIG_DIR = ROOT / "results" / "figures"


def _load_metrics() -> dict[str, list[float]]:
    rows = list(csv.DictReader(METRICS_PATH.open()))
    return {
        "epoch": [int(r["epoch"]) for r in rows],
        "train_loss": [float(r["train_loss"]) for r in rows],
        "test_loss": [float(r["test_loss"]) for r in rows],
        "train_iou": [float(r["train_iou"]) for r in rows],
        "test_iou": [float(r["test_iou"]) for r in rows],
    }


def plot_loss(m: dict[str, list[float]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(m["epoch"], m["train_loss"], label="Treino", color="#1f77b4", linewidth=2)
    ax.plot(m["epoch"], m["test_loss"], label="Teste",  color="#d62728", linewidth=2)
    ax.set_xlabel("Época")
    ax.set_ylabel("Loss (BCEWithLogits)")
    ax.set_title("Função de perda por época")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_iou(m: dict[str, list[float]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(m["epoch"], m["train_iou"], label="Treino", color="#1f77b4", linewidth=2)
    ax.plot(m["epoch"], m["test_iou"], label="Teste",  color="#d62728", linewidth=2)
    best_idx = max(range(len(m["test_iou"])), key=lambda i: m["test_iou"][i])
    ax.axvline(m["epoch"][best_idx], color="gray", linestyle="--", alpha=0.6,
               label=f"Melhor (ep {m['epoch'][best_idx]}, "
                     f"IoU={m['test_iou'][best_idx]:.3f})")
    ax.set_xlabel("Época")
    ax.set_ylabel("Índice de Jaccard (IoU)")
    ax.set_title("Índice de Jaccard por época")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_full_test(model: torch.nn.Module, loader: DataLoader,
                       device: torch.device) -> tuple[float, float]:
    """IoU e loss médios em todo o conjunto de teste."""
    model.eval()
    loss_fn = torch.nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_iou = 0.0
    n = 0
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, masks).item()
            total_iou += binary_iou(logits, masks).item()
            n += 1
    return total_loss / n, total_iou / n


def plot_predictions(model: torch.nn.Module, dataset: FloodDataset,
                     device: torch.device, indices: list[int], out: Path) -> None:
    model.eval()
    n = len(indices)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    with torch.no_grad():
        for row, idx in enumerate(indices):
            image, mask = dataset[idx]
            logits = model(image.unsqueeze(0).to(device))
            pred = (torch.sigmoid(logits) > 0.5).float().cpu().squeeze().numpy()
            iou_val = binary_iou(logits, mask.unsqueeze(0).to(device)).item()

            img_show = denormalize(image).permute(1, 2, 0).numpy()
            mask_show = mask.squeeze(0).numpy()

            axes[row, 0].imshow(img_show)
            axes[row, 0].set_title(f"Imagem #{dataset.get_id(idx)}")
            axes[row, 0].axis("off")

            axes[row, 1].imshow(mask_show, cmap="gray", vmin=0, vmax=1)
            axes[row, 1].set_title("Máscara verdadeira")
            axes[row, 1].axis("off")

            axes[row, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
            axes[row, 2].set_title(f"Predição (IoU={iou_val:.3f})")
            axes[row, 2].axis("off")

    fig.suptitle("Predições do melhor modelo sobre o conjunto de teste",
                 fontsize=13, y=1.0)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("=" * 60)
    print("Módulo 6 — Avaliação e gráficos")
    print("=" * 60)

    # 1) Gráficos a partir do CSV
    m = _load_metrics()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_loss(m, FIG_DIR / "loss_curve.png")
    plot_iou(m, FIG_DIR / "iou_curve.png")
    print("Gráficos guardados:")
    print(f"  - results/figures/loss_curve.png")
    print(f"  - results/figures/iou_curve.png")

    # 2) Métricas finais com o melhor checkpoint
    device = pick_device()
    split = load_split()
    test_ds = FloodDataset(IMG_DIR, MASK_DIR, image_ids=split["test"], size=256)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)

    model = UNet(in_channels=3, out_channels=1).to(device)
    ckpt = torch.load(BEST_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"\nCheckpoint carregado: best.pt (época {ckpt['epoch']}, "
          f"test_iou registado={ckpt['test_iou']:.4f})")

    test_loss, test_iou = evaluate_full_test(model, test_loader, device)
    print(f"\nMétricas finais (todo o conjunto de teste, n={len(test_ds)}):")
    print(f"  Loss : {test_loss:.4f}")
    print(f"  IoU  : {test_iou:.4f}  ({test_iou*100:.2f}%)")

    # 3) Visualização de predições — escolhe 6 amostras de teste
    pred_indices = [0, 5, 12, 25, 35, 50]
    pred_indices = [i for i in pred_indices if i < len(test_ds)]
    plot_predictions(model, test_ds, device, pred_indices,
                     FIG_DIR / "predictions.png")
    print(f"  - results/figures/predictions.png ({len(pred_indices)} amostras)")

    print("=" * 60)
    print("Avaliação concluída ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
