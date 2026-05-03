---
title: Deteção de Zonas Inundadas
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: mit
short_description: Segmentação semântica de inundações com U-Net (PyTorch)
---

# 🌊 Deteção de Zonas Inundadas — U-Net

Demo interactiva da rede **U-Net** treinada em PyTorch para segmentação
semântica binária de zonas inundadas em fotografias aéreas.

Carrega uma imagem (ou usa um dos exemplos) — o modelo devolve a máscara
prevista, um overlay visual e a percentagem da imagem classificada como
inundada.

## Sobre o modelo

- **Arquitetura:** U-Net clássico (Ronneberger et al., 2015) com BatchNorm
- **Parâmetros treináveis:** ~31 M
- **Resolução interna:** 256×256
- **Função de perda:** BCEWithLogitsLoss
- **Otimizador:** Adam (lr = 1e-3)
- **Épocas de treino:** 50
- **Dataset:** [Flood Area Segmentation (Kaggle)](https://www.kaggle.com/datasets/faizalkarim/flood-area-segmentation) — 290 pares imagem/máscara
- **Resultado:** **IoU em teste = 0.7225** (Jaccard index)

## Repositório

Código completo, relatório e treino: [github.com/CunhaVaz/Segmentacao-de-areas-inundadas](https://github.com/CunhaVaz/Segmentacao-de-areas-inundadas)

## Limitações

O modelo foi treinado a partir do zero num dataset de apenas 290 imagens.
Em cenas urbanas com inundações dispersas pode falhar. Cenas com grandes
massas de água contínua (rios, planícies submersas) são as melhor servidas.

## Autor

Francisco Vaz — IADE, Visão por Computador, 2026.
