"""Módulo 4 — Arquitectura U-Net.

Implementação clássica do U-Net (Ronneberger et al., 2015) para
segmentação semântica binária. A rede recebe imagens RGB (3 canais) e
devolve logits com 1 canal por pixel.

Notas:
- Usa BatchNorm (variação comum em relação ao paper original).
- O output são logits — a sigmoid é aplicada implicitamente pelo
  `BCEWithLogitsLoss` durante o treino (mais estável numericamente).
- A entrada deve ter altura/largura múltipla de 16 (4 down-samplings).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Bloco (Conv 3x3 → BN → ReLU) repetido duas vezes."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """Downsampling: MaxPool2d → DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Upsampling: ConvTranspose2d → concat com skip → DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Em entradas múltiplas de 16, x e skip já têm o mesmo H/W.
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """U-Net para segmentação semântica binária (out_channels=1)."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 64) -> None:
        super().__init__()
        # Encoder
        self.inc = DoubleConv(in_channels, base)            # 3   -> 64
        self.down1 = Down(base, base * 2)                   # 64  -> 128
        self.down2 = Down(base * 2, base * 4)               # 128 -> 256
        self.down3 = Down(base * 4, base * 8)               # 256 -> 512
        # Bottleneck
        self.down4 = Down(base * 8, base * 16)              # 512 -> 1024
        # Decoder
        self.up1 = Up(base * 16, base * 8)                  # 1024 -> 512
        self.up2 = Up(base * 8, base * 4)                   # 512  -> 256
        self.up3 = Up(base * 4, base * 2)                   # 256  -> 128
        self.up4 = Up(base * 2, base)                       # 128  -> 64
        # Saída (logits)
        self.outc = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)        # (B, 64,  256, 256)
        x2 = self.down1(x1)     # (B, 128, 128, 128)
        x3 = self.down2(x2)     # (B, 256, 64,  64)
        x4 = self.down3(x3)     # (B, 512, 32,  32)
        x5 = self.down4(x4)     # (B, 1024,16,  16)   <-- bottleneck
        x = self.up1(x5, x4)    # (B, 512, 32,  32)
        x = self.up2(x, x3)     # (B, 256, 64,  64)
        x = self.up3(x, x2)     # (B, 128, 128, 128)
        x = self.up4(x, x1)     # (B, 64,  256, 256)
        return self.outc(x)     # (B, 1,   256, 256)   <-- logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
