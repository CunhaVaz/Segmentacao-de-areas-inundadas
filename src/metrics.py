"""Métricas para segmentação binária."""

from __future__ import annotations

import torch

EPS = 1e-7


def binary_iou(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Índice de Jaccard (IoU) binário, calculado por imagem e devolvido em média no batch.

    Args:
        logits:   tensor (B, 1, H, W) com logits do modelo (sem sigmoid).
        targets:  tensor (B, 1, H, W) com máscara binária {0, 1}.
        threshold: limiar para binarizar a probabilidade prevista.

    Returns:
        IoU médio do batch (escalar tensor).
    """
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    targets = (targets > 0.5).float()

    # Soma por imagem (mantemos batch, eliminamos C, H, W)
    dims = (1, 2, 3)
    intersection = (preds * targets).sum(dim=dims)
    union = preds.sum(dim=dims) + targets.sum(dim=dims) - intersection
    iou = (intersection + EPS) / (union + EPS)
    return iou.mean()
