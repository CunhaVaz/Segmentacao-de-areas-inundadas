# Segmentação de Áreas Inundadas

Trabalho da disciplina de **Visão por Computador** (IADE).
Detecção de zonas inundadas em fotografias aéreas usando uma rede neural **U-Net** em **PyTorch** (semantic segmentation binária).

## Objetivo

Diferenciar, ao nível do pixel, zonas inundadas de zonas não inundadas, treinando um modelo U-Net sobre o dataset **Flood Area Segmentation**.

## Dataset

- **Fonte:** [Flood Area Segmentation (Kaggle)](https://www.kaggle.com/datasets/faizalkarim/flood-area-segmentation)
- **Conteúdo:** 290 pares imagem/máscara
  - `Image/N.jpg` — fotografia aérea
  - `Mask/N.png` — máscara binária (1 = inundado, 0 = não inundado)

> O dataset não está versionado no repositório (é demasiado grande). Coloque o `archive.zip` na raiz e o script de setup extrai-o para `data/`.

## Estrutura do projeto

```
.
├── data/                # Imagens e máscaras (não versionado)
│   ├── Image/
│   ├── Mask/
│   └── metadata.csv
├── src/                 # Código-fonte (módulos Python)
│   ├── dataset.py       # FloodDataset (PyTorch)
│   ├── model.py         # Arquitetura U-Net
│   ├── train.py         # Loop de treino
│   └── evaluate.py      # Métricas e visualizações
├── notebooks/           # Notebooks exploratórios
├── results/
│   ├── figures/         # Gráficos (loss, IoU, predições)
│   ├── checkpoints/     # Modelos treinados
│   └── metrics/         # CSVs de métricas por época
├── docs/                # Relatório final (.docx)
├── requirements.txt
└── README.md
```

## Setup

```bash
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
unzip archive.zip -d data/
```

## Pipeline (módulo a módulo)

1. **Setup** — ambiente, dataset, estrutura de pastas.
2. **Dataset** — `FloodDataset` (PyTorch `Dataset`), redimensiona para 256×256.
3. **Split** — divisão treino/teste + `DataLoader` + visualização de amostras.
4. **U-Net** — arquitetura encoder/decoder com skip connections.
5. **Treino** — loop com `BCEWithLogitsLoss` + Adam, métricas por época.
6. **Avaliação** — gráficos de *loss* e *IoU* (treino vs. teste).
7. **Relatório** — documento Word profissional.

## Hardware

Treinado em MacBook Apple M3 Pro com aceleração **MPS** (Metal Performance Shaders).

## Autor

**Francisco Vaz** ([@CunhaVaz](https://github.com/CunhaVaz))
IADE — Visão por Computador, 2026.
