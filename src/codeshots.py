"""Renderiza ficheiros .py como imagens PNG (estilo screenshot do VS Code)
para inclusão no relatório. Usa Pygments com tema escuro 'monokai'.

Ficheiros mais longos do que MAX_LINES são divididos em vários chunks,
para garantir que cada PNG cabe numa página A4 sem sobreposições no Word.
A numeração de linhas é contínua entre chunks.
"""

from __future__ import annotations

from pathlib import Path

from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.lexers import PythonLexer

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "results" / "code_images"

# Acima deste número de linhas, o ficheiro é dividido em vários PNGs.
MAX_LINES = 60

FONT_CANDIDATES = [
    "/System/Library/Fonts/Menlo.ttc",
    "Menlo",
    "Monaco",
    "DejaVu Sans Mono",
]

FILES = [
    "check_setup.py",
    "dataset.py",
    "split.py",
    "model.py",
    "metrics.py",
    "train.py",
    "evaluate.py",
]


def _make_formatter(linenostart: int = 1) -> ImageFormatter:
    common = dict(
        style="monokai",
        font_size=14,
        line_numbers=True,
        line_pad=2,
        image_pad=14,
        line_number_bg="#272822",
        line_number_fg="#888888",
        image_format="PNG",
        linenostart=linenostart,
    )
    last_err: Exception | None = None
    for font in FONT_CANDIDATES:
        try:
            return ImageFormatter(font_name=font, **common)
        except Exception as e:
            last_err = e
            continue
    try:
        return ImageFormatter(**common)
    except Exception:
        if last_err is not None:
            raise last_err
        raise


def _chunk_lines(code: str, max_lines: int) -> list[tuple[int, str]]:
    """Divide o código em pedaços de até max_lines, devolvendo
    tuplos (linha_inicial_1based, conteudo)."""
    lines = code.splitlines()
    n = len(lines)
    if n <= max_lines:
        return [(1, code)]
    # Distribuir o mais uniformemente possível.
    n_chunks = (n + max_lines - 1) // max_lines
    base = n // n_chunks
    extra = n % n_chunks
    chunks: list[tuple[int, str]] = []
    start = 0
    for i in range(n_chunks):
        size = base + (1 if i < extra else 0)
        end = start + size
        chunk = "\n".join(lines[start:end])
        chunks.append((start + 1, chunk))
        start = end
    return chunks


def _strip_old(name: str) -> None:
    """Remove ficheiros antigos do mesmo grupo (name.png e name_pN.png)."""
    for old in OUT_DIR.glob(f"{name}*.png"):
        old.unlink()


def render_file(path: Path) -> list[Path]:
    code = path.read_text(encoding="utf-8")
    chunks = _chunk_lines(code, MAX_LINES)

    name = path.stem
    _strip_old(name)
    out_paths: list[Path] = []
    for idx, (start_line, chunk_code) in enumerate(chunks):
        formatter = _make_formatter(linenostart=start_line)
        img_bytes = highlight(chunk_code, PythonLexer(), formatter)
        suffix = "" if idx == 0 else f"_p{idx + 1}"
        out = OUT_DIR / f"{name}{suffix}.png"
        out.write_bytes(img_bytes)
        out_paths.append(out)
    return out_paths


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"A renderizar screenshots de código (max {MAX_LINES} linhas/PNG):")
    for fname in FILES:
        src = SRC_DIR / fname
        if not src.exists():
            print(f"  ! ignorado (não existe): {fname}")
            continue
        outs = render_file(src)
        sizes = ", ".join(f"{p.stat().st_size/1024:.0f}KB" for p in outs)
        if len(outs) == 1:
            print(f"  ✓ {fname:<22} -> 1 imagem ({sizes})")
        else:
            print(f"  ✓ {fname:<22} -> {len(outs)} imagens ({sizes})")
    print(f"\nGuardado em: {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
