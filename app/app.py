"""Demo Gradio — segmentação de zonas inundadas com U-Net.

Carrega o modelo treinado (best.pt) e expõe uma interface web que
recebe uma imagem do utilizador e devolve:
- a máscara binária prevista
- um overlay (imagem + máscara colorida)
- a fração de pixels classificados como inundados
"""

from __future__ import annotations

import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from model import UNet

ROOT = Path(__file__).resolve().parent
CKPT_PATH = ROOT / "best.pt"
EXAMPLES_DIR = ROOT / "examples"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SIZE = 256

DEVICE = torch.device("cpu")  # HF Spaces grátis = CPU


def load_model() -> UNet:
    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Modelo carregado: best.pt (época {ckpt.get('epoch', '?')}, "
          f"test_iou={ckpt.get('test_iou', float('nan')):.4f})")
    return model


MODEL = load_model()
NORMALIZE = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def preprocess(image: Image.Image) -> tuple[torch.Tensor, tuple[int, int]]:
    image = image.convert("RGB")
    original_size = image.size  # (W, H)
    image_resized = image.resize((SIZE, SIZE), Image.BILINEAR)
    tensor = transforms.functional.to_tensor(image_resized)
    tensor = NORMALIZE(tensor).unsqueeze(0).to(DEVICE)
    return tensor, original_size


def make_overlay(image: Image.Image, mask: np.ndarray,
                 color: tuple[int, int, int] = (30, 144, 255),
                 alpha: float = 0.45) -> Image.Image:
    """Sobrepõe a máscara prevista (azul) sobre a imagem original."""
    image = image.convert("RGB")
    base = np.array(image, dtype=np.float32)
    overlay = base.copy()
    mask_bool = mask.astype(bool)
    color_arr = np.array(color, dtype=np.float32)
    overlay[mask_bool] = (1 - alpha) * base[mask_bool] + alpha * color_arr
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))


def predict(image: Image.Image) -> tuple[Image.Image, Image.Image, str]:
    if image is None:
        return None, None, "⚠️ Nenhuma imagem fornecida."

    t0 = time.time()
    tensor, original_size = preprocess(image)

    with torch.no_grad():
        logits = MODEL(tensor)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

    mask_small = (prob > 0.5).astype(np.uint8) * 255
    mask_pil = Image.fromarray(mask_small, mode="L").resize(
        original_size, Image.NEAREST)
    mask_np_full = (np.array(mask_pil) > 127).astype(np.uint8)

    overlay = make_overlay(image, mask_np_full)

    flooded_pct = float(mask_np_full.mean()) * 100
    elapsed_ms = (time.time() - t0) * 1000
    if flooded_pct < 1:
        verdict = "**Sem zonas inundadas detectadas.**"
    elif flooded_pct < 10:
        verdict = "**Inundação ligeira/pontual.**"
    elif flooded_pct < 35:
        verdict = "**Inundação moderada.**"
    else:
        verdict = "**Inundação extensa.**"

    info = (f"### Resultado\n\n"
            f"{verdict}\n\n"
            f"- **Pixels classificados como inundados:** {flooded_pct:.2f} %\n"
            f"- **Tempo de inferência:** {elapsed_ms:.0f} ms\n"
            f"- **Resolução de processamento:** {SIZE}×{SIZE} px (interna)\n"
            f"- **Modelo:** U-Net (~31 M parâmetros), IoU em teste = 0.7225")
    return mask_pil, overlay, info


examples = sorted(EXAMPLES_DIR.glob("*.jpg")) if EXAMPLES_DIR.exists() else []
example_paths = [[str(p)] for p in examples]

with gr.Blocks(title="Deteção de Zonas Inundadas — U-Net") as demo:
    gr.Markdown(
        """
        # 🌊 Deteção de Zonas Inundadas — U-Net

        Demo interactiva da rede **U-Net** treinada em PyTorch para
        **segmentação semântica binária** de zonas inundadas em fotografias aéreas.

        **Como usar:** carrega uma imagem (ou clica num dos exemplos)
        e clica em **Analisar**. O modelo classifica cada pixel como
        *inundado* ou *não inundado* e devolve a máscara prevista, um
        overlay visual e a percentagem da imagem afectada.

        > Trabalho académico — IADE, Visão por Computador.
        > Repositório: [github.com/CunhaVaz/Segmentacao-de-areas-inundadas](https://github.com/CunhaVaz/Segmentacao-de-areas-inundadas)
        """
    )
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="pil", label="Imagem aérea de entrada",
                           height=320)
            btn = gr.Button("🔎 Analisar", variant="primary")
            if example_paths:
                gr.Examples(examples=example_paths, inputs=inp,
                            label="Exemplos do dataset")
        with gr.Column(scale=1):
            mask_out = gr.Image(label="Máscara prevista (branco = inundado)",
                                height=320)
            overlay_out = gr.Image(label="Overlay sobre a imagem original",
                                   height=320)
            info_out = gr.Markdown()

    btn.click(predict, inputs=inp, outputs=[mask_out, overlay_out, info_out])
    inp.change(predict, inputs=inp, outputs=[mask_out, overlay_out, info_out])

if __name__ == "__main__":
    demo.launch()
