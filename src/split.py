"""Módulo 3 — Split treino/teste.

Gera um split aleatório reprodutível (80/20) e persiste-o em `data/split.json`,
para que o treino e a avaliação usem exactamente os mesmos IDs.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "Image"
SPLIT_PATH = ROOT / "data" / "split.json"

SEED = 42
TEST_FRACTION = 0.20


def make_split(test_fraction: float = TEST_FRACTION, seed: int = SEED) -> dict[str, list[str]]:
    """Gera um split treino/teste e devolve um dict {'train': [...], 'test': [...]}."""
    ids = sorted(p.stem for p in IMG_DIR.glob("*.jpg"))
    rng = random.Random(seed)
    rng.shuffle(ids)

    n_test = int(round(len(ids) * test_fraction))
    test_ids = sorted(ids[:n_test])
    train_ids = sorted(ids[n_test:])

    return {"train": train_ids, "test": test_ids}


def save_split(split: dict[str, list[str]], path: Path = SPLIT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)


def load_split(path: Path = SPLIT_PATH) -> dict[str, list[str]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    print("=" * 60)
    print(f"Módulo 3 — A gerar split com seed={SEED}, test_fraction={TEST_FRACTION}")
    print("=" * 60)

    split = make_split()
    save_split(split)

    print(f"Treino: {len(split['train'])} imagens")
    print(f"Teste : {len(split['test'])} imagens")
    print(f"Total : {len(split['train']) + len(split['test'])}")
    print(f"Guardado em: {SPLIT_PATH.relative_to(ROOT)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
