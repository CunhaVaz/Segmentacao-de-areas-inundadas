"""Módulo 2 — FloodDataset.

Classe `Dataset` do PyTorch para o dataset Flood Area Segmentation.
Cada item devolve um par (imagem, máscara) já pré-processado:
    - imagem: tensor float32 com shape (3, H, W), normalizado com stats ImageNet
    - máscara: tensor float32 binário com shape (1, H, W), valores em {0.0, 1.0}
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_SIZE = 256


class FloodDataset(Dataset):
    """Dataset de pares imagem/máscara para segmentação binária de inundações.

    Args:
        image_dir: pasta com as imagens `.jpg`.
        mask_dir:  pasta com as máscaras `.png`.
        image_ids: lista opcional de IDs (sem extensão) a usar. Se None, usa todos.
        size:      resolução de saída (quadrada). Tem de ser múltiplo de 16 para U-Net.
    """

    def __init__(
        self,
        image_dir: str | Path,
        mask_dir: str | Path,
        image_ids: list[str] | None = None,
        size: int = DEFAULT_SIZE,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.size = size

        if image_ids is None:
            image_ids = sorted(p.stem for p in self.image_dir.glob("*.jpg"))
        self.image_ids = image_ids

        self.normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_id = self.image_ids[idx]
        image_path = self.image_dir / f"{image_id}.jpg"
        mask_path = self.mask_dir / f"{image_id}.png"

        # Imagens vêm em modo "P" (paleta): converter para RGB.
        image = Image.open(image_path).convert("RGB")
        # Máscaras: garantir grayscale (modo "L").
        mask = Image.open(mask_path).convert("L")

        # Resize: bilinear na imagem, nearest na máscara (não cria valores intermédios).
        image = TF.resize(image, [self.size, self.size], interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.size, self.size], interpolation=TF.InterpolationMode.NEAREST)

        # PIL -> Tensor [0, 1]
        image_tensor = TF.to_tensor(image)              # shape (3, H, W), float32
        mask_tensor = TF.to_tensor(mask)                # shape (1, H, W), float32 em [0, 1]

        # Normalização da imagem (estatísticas ImageNet)
        image_tensor = self.normalize(image_tensor)

        # Binarização da máscara: valores > 0.5 viram 1.0, restantes 0.0
        mask_tensor = (mask_tensor > 0.5).float()

        return image_tensor, mask_tensor

    def get_id(self, idx: int) -> str:
        """Devolve o ID original (nome sem extensão) do item `idx`. Útil para debug."""
        return self.image_ids[idx]


def denormalize(image_tensor: torch.Tensor) -> torch.Tensor:
    """Inverte a normalização ImageNet — útil para visualização."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1).to(image_tensor.device)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1).to(image_tensor.device)
    return (image_tensor * std + mean).clamp(0.0, 1.0)
