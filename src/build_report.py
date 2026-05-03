"""Módulo 7 — Geração do relatório Word.

Constrói o documento `docs/Relatorio_Deteccao_Zonas_Inundadas.docx`
seguindo a estrutura pedida pelo enunciado da disciplina e incluindo:
- introdução, dataset, metodologia, resultados, conclusões;
- screenshots do código (renderizados por `codeshots.py`);
- gráficos de loss e IoU por época;
- visualização de predições do melhor modelo.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
CODE_DIR = ROOT / "results" / "code_images"
METRICS_PATH = ROOT / "results" / "metrics" / "training_log.csv"
OUT_PATH = ROOT / "docs" / "Relatorio_Deteccao_Zonas_Inundadas.docx"

AUTHOR = "Francisco Vaz"
COURSE = "Visão por Computador"
INSTITUTION = "IADE — Universidade Europeia"
GITHUB_URL = "https://github.com/CunhaVaz/Segmentacao-de-areas-inundadas"


# ---------- helpers de formatação ----------

def add_page_break(doc: Document) -> None:
    doc.add_page_break()


def add_caption(doc: Document, label: str, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"{label} — {text}")
    run.italic = True
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def add_figure(doc: Document, image_path: Path, caption: str, width_cm: float = 15.0,
               fig_counter: dict = None) -> None:
    if not image_path.exists():
        doc.add_paragraph(f"[FIGURA EM FALTA: {image_path.name}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(image_path), width=Cm(width_cm))
    if fig_counter is not None:
        fig_counter["n"] += 1
        add_caption(doc, f"Figura {fig_counter['n']}", caption)
    else:
        add_caption(doc, "Figura", caption)


def _code_parts(name: str) -> list[Path]:
    """Devolve os ficheiros .png de código em ordem (name.png, name_p2.png, ...)."""
    main = CODE_DIR / f"{name}.png"
    parts: list[Path] = []
    if main.exists():
        parts.append(main)
    for p in sorted(CODE_DIR.glob(f"{name}_p*.png"),
                    key=lambda p: int(p.stem.split("_p")[-1])):
        parts.append(p)
    return parts


def add_code_screenshot(doc: Document, name: str, caption: str, width_cm: float = 16.0,
                        fig_counter: dict = None) -> None:
    parts = _code_parts(name)
    if not parts:
        doc.add_paragraph(f"[FIGURA EM FALTA: {name}.png]")
        return
    if len(parts) == 1:
        add_figure(doc, parts[0], caption, width_cm, fig_counter)
        return
    # Múltiplos chunks: cada parte é uma figura própria, com legenda numerada.
    for i, part in enumerate(parts, start=1):
        suffix = f" (parte {i}/{len(parts)})"
        add_figure(doc, part, caption + suffix, width_cm, fig_counter)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    if level == 1:
        for run in h.runs:
            run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)


def set_cell_bg(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def add_metrics_table(doc: Document, table_counter: dict) -> None:
    rows = list(csv.DictReader(METRICS_PATH.open()))
    last = rows[-1]
    best = max(rows, key=lambda r: float(r["test_iou"]))
    total_time = sum(float(r["epoch_seconds"]) for r in rows)

    table = doc.add_table(rows=6, cols=2)
    table.style = "Light Grid Accent 1"
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER

    data = [
        ("Métrica", "Valor"),
        ("Melhor IoU em teste", f"{float(best['test_iou']):.4f}  (época {best['epoch']})"),
        ("Loss em teste (no melhor)", f"{float(best['test_loss']):.4f}"),
        ("IoU final em treino", f"{float(last['train_iou']):.4f}"),
        ("IoU final em teste", f"{float(last['test_iou']):.4f}"),
        ("Tempo total de treino", f"{total_time:.1f} s  (~{total_time/60:.1f} min)"),
    ]
    for i, (k, v) in enumerate(data):
        cells = table.rows[i].cells
        cells[0].text = k
        cells[1].text = v
        for cell in cells:
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(11)
        if i == 0:
            for cell in cells:
                set_cell_bg(cell, "1F4E79")
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.bold = True
                        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    table_counter["n"] += 1
    add_caption(doc, f"Tabela {table_counter['n']}",
                "Resumo das métricas finais de treino e avaliação.")


def set_default_font(doc: Document) -> None:
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)


# ---------- conteúdo ----------

def build() -> None:
    doc = Document()
    set_default_font(doc)

    # margens
    for section in doc.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    fig_counter = {"n": 0}
    table_counter = {"n": 0}

    # ============ CAPA ============
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(INSTITUTION)
    r.bold = True
    r.font.size = Pt(14)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(COURSE)
    r.font.size = Pt(13)

    for _ in range(6):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Deteção de Zonas Inundadas com Semantic Segmentation")
    r.bold = True
    r.font.size = Pt(24)
    r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Implementação de uma rede U-Net em PyTorch")
    r.italic = True
    r.font.size = Pt(14)

    for _ in range(8):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"Autor: {AUTHOR}")
    r.font.size = Pt(12)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"Repositório: {GITHUB_URL}")
    r.font.size = Pt(11)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(date.today().strftime("%d de %B de %Y").replace(
        "January", "janeiro").replace("February", "fevereiro").replace(
        "March", "março").replace("April", "abril").replace(
        "May", "maio").replace("June", "junho").replace(
        "July", "julho").replace("August", "agosto").replace(
        "September", "setembro").replace("October", "outubro").replace(
        "November", "novembro").replace("December", "dezembro"))
    r.font.size = Pt(11)

    add_page_break(doc)

    # ============ RESUMO ============
    add_heading(doc, "Resumo", level=1)
    doc.add_paragraph(
        "Este trabalho aborda o problema de deteção pixel-a-pixel de zonas "
        "inundadas em fotografias aéreas, recorrendo a uma rede neural "
        "convolucional do tipo U-Net implementada em PyTorch. O conjunto de "
        "dados utilizado é o Flood Area Segmentation, disponibilizado no "
        "Kaggle, contendo 290 pares (imagem, máscara) de cenas urbanas e "
        "rurais em diversos estados de inundação."
    )
    doc.add_paragraph(
        "A pipeline foi organizada em sete módulos sucessivos — preparação do "
        "ambiente, criação da classe Dataset, divisão treino/teste, "
        "implementação da arquitetura U-Net, treino, avaliação e geração do "
        "presente relatório — cada um implementado num ficheiro Python "
        "independente e validado antes de avançar para o seguinte."
    )
    doc.add_paragraph(
        "O modelo foi treinado durante 50 épocas com função de perda "
        "BCEWithLogitsLoss e otimizador Adam (lr = 1×10⁻³). Foi obtido um "
        "índice de Jaccard (IoU) de 0,7225 (72,25 %) no conjunto de teste, "
        "com convergência estável e sem overfitting significativo (IoU em "
        "treino = 0,7422)."
    )

    add_page_break(doc)

    # ============ 1. INTRODUÇÃO ============
    add_heading(doc, "1. Introdução", level=1)
    doc.add_paragraph(
        "As inundações são um dos eventos meteorológicos extremos com maior "
        "impacto humano e económico. A capacidade de identificar "
        "automaticamente, a partir de imagens aéreas, as zonas afectadas é "
        "um instrumento valioso para coordenar resposta a emergências, "
        "avaliar danos e suportar políticas públicas de mitigação."
    )
    doc.add_paragraph(
        "O objetivo deste trabalho, conforme o enunciado da atividade, é "
        "desenvolver um algoritmo capaz de diferenciar zonas inundadas de "
        "zonas não inundadas no conjunto de dados Flood Area Segmentation, "
        "através de uma rede neural do tipo U-Net implementada em PyTorch. "
        "O problema é formulado como segmentação semântica binária: para "
        "cada pixel da imagem de entrada, prever a probabilidade de estar "
        "inundado."
    )
    doc.add_paragraph(
        "A arquitetura U-Net (Ronneberger et al., 2015) foi originalmente "
        "proposta para segmentação biomédica e tornou-se padrão de referência "
        "em problemas de segmentação densa devido às suas skip connections "
        "que combinam características semânticas profundas com detalhe "
        "espacial preservado pelo encoder."
    )
    doc.add_paragraph(
        "O documento está organizado da seguinte forma: a Secção 2 descreve "
        "o conjunto de dados; a Secção 3 detalha a metodologia (pipeline de "
        "pré-processamento, divisão treino/teste, arquitetura U-Net, "
        "configuração do treino e métricas); a Secção 4 apresenta os "
        "resultados quantitativos e qualitativos; a Secção 5 discute o que "
        "foi observado e a Secção 6 conclui."
    )

    # ============ 2. DATASET ============
    add_heading(doc, "2. Conjunto de Dados", level=1)
    doc.add_paragraph(
        "O conjunto de dados utilizado é o Flood Area Segmentation, "
        "disponível em https://www.kaggle.com/datasets/faizalkarim/"
        "flood-area-segmentation. Contém 290 pares de imagens:"
    )
    doc.add_paragraph(
        "fotografias aéreas RGB em formato JPEG, com resolução variável;",
        style="List Bullet")
    doc.add_paragraph(
        "máscaras binárias correspondentes, em formato PNG (escala de "
        "cinzentos), em que cada pixel codifica se a posição correspondente "
        "está inundada (valor não-zero) ou não (valor zero).",
        style="List Bullet")
    doc.add_paragraph(
        "Após binarização das máscaras com limiar 0.5 e medição da fração de "
        "pixels positivos por imagem, observou-se que em média 40,71 % dos "
        "pixels do conjunto correspondem a zonas inundadas (mediana 37,28 %, "
        "min 4,27 %, max 87,92 %), constituindo um conjunto razoavelmente "
        "balanceado para treino sem necessidade de pesagem de classes."
    )
    add_figure(doc, FIG_DIR / "dataset_samples.png",
               "Quatro amostras do conjunto de dados (coluna esquerda: imagem "
               "original; coluna direita: máscara binária correspondente).",
               width_cm=12.0, fig_counter=fig_counter)

    # ============ 3. METODOLOGIA ============
    add_heading(doc, "3. Metodologia", level=1)
    doc.add_paragraph(
        "A solução foi implementada de forma modular em Python 3.13 com "
        "PyTorch 2.11. Todo o desenvolvimento foi feito num MacBook Pro "
        "com Apple M3 Pro, utilizando aceleração de hardware MPS (Metal "
        "Performance Shaders). O código está organizado em sete ficheiros, "
        "cada um responsável por uma fase distinta do pipeline."
    )

    # 3.1 Pré-processamento
    add_heading(doc, "3.1. Pipeline de pré-processamento", level=2)
    doc.add_paragraph(
        "Foi implementada a classe FloodDataset (subclasse de "
        "torch.utils.data.Dataset). Para cada amostra, o método __getitem__ "
        "executa as seguintes operações:"
    )
    doc.add_paragraph(
        "leitura da imagem em modo paleta (P) e conversão para RGB com PIL;",
        style="List Number")
    doc.add_paragraph(
        "leitura da máscara em escala de cinzentos (modo L);",
        style="List Number")
    doc.add_paragraph(
        "redimensionamento para 256×256 pixels — interpolação bilinear na "
        "imagem e nearest-neighbour na máscara, para preservar valores "
        "binários sem introduzir intermediários;",
        style="List Number")
    doc.add_paragraph(
        "conversão para tensor PyTorch e normalização da imagem com as "
        "estatísticas do ImageNet (médias e desvios padrão por canal);",
        style="List Number")
    doc.add_paragraph(
        "binarização da máscara com limiar 0.5, garantindo que o tensor de "
        "saída contém apenas valores em {0,0; 1,0}.",
        style="List Number")
    add_code_screenshot(doc, "dataset",
                        "Implementação da classe FloodDataset (src/dataset.py).",
                        fig_counter=fig_counter)

    # 3.2 Split
    add_heading(doc, "3.2. Divisão treino/teste", level=2)
    doc.add_paragraph(
        "A divisão dos 290 exemplos em conjuntos de treino e teste foi feita "
        "de forma aleatória reprodutível, com seed fixa (seed = 42) e "
        "fração de teste de 20 %. Os identificadores resultantes são "
        "persistidos em data/split.json para garantir consistência absoluta "
        "entre o treino, a avaliação e qualquer reprodução futura. "
        "O resultado foi 232 imagens de treino e 58 de teste."
    )
    doc.add_paragraph(
        "Verificou-se a posteriori que a fração média de pixels inundados é "
        "de 40,80 % no conjunto de treino e 40,35 % no conjunto de teste — "
        "uma diferença inferior a 0,5 pontos percentuais — pelo que não foi "
        "necessária estratificação adicional."
    )
    add_code_screenshot(doc, "split",
                        "Geração reprodutível do split treino/teste (src/split.py).",
                        fig_counter=fig_counter)

    # 3.3 U-Net
    add_heading(doc, "3.3. Arquitetura U-Net", level=2)
    doc.add_paragraph(
        "A rede implementada segue o paper original de Ronneberger et al. "
        "(2015), com pequenas adaptações modernas (Batch Normalization e "
        "padding nas convoluções para preservar dimensão espacial)."
    )
    doc.add_paragraph(
        "Encoder (caminho contractivo): quatro níveis de processamento. "
        "Cada nível aplica um bloco DoubleConv (Conv 3×3 → BN → ReLU, "
        "repetido duas vezes) seguido de MaxPool 2×2. Os números de canais "
        "são 3 → 64 → 128 → 256 → 512.",
        style="List Bullet")
    doc.add_paragraph(
        "Bottleneck: bloco DoubleConv com 1024 canais a uma resolução "
        "espacial de 16×16.",
        style="List Bullet")
    doc.add_paragraph(
        "Decoder (caminho expansivo): quatro níveis simétricos ao encoder. "
        "Cada nível faz uma ConvTranspose 2×2 (upsampling × 2), concatena com "
        "a feature map correspondente do encoder (skip connection) e aplica "
        "um DoubleConv. Os canais reduzem 1024 → 512 → 256 → 128 → 64.",
        style="List Bullet")
    doc.add_paragraph(
        "Camada de saída: convolução 1×1 que projeta para 1 canal (logits). "
        "A sigmoid é aplicada implicitamente pela função de perda durante o "
        "treino, por estabilidade numérica.",
        style="List Bullet")
    doc.add_paragraph(
        "A rede tem 31 037 633 parâmetros treináveis (~31 milhões), valor "
        "consistente com o U-Net clássico. A entrada deve ser múltipla de 16 "
        "em ambas as dimensões espaciais devido aos quatro downsamplings — a "
        "resolução escolhida (256×256) satisfaz esta restrição."
    )
    add_code_screenshot(doc, "model",
                        "Definição completa da arquitetura U-Net (src/model.py).",
                        fig_counter=fig_counter)

    # 3.4 Treino
    add_heading(doc, "3.4. Configuração do treino", level=2)
    doc.add_paragraph(
        "O loop de treino foi implementado em src/train.py com os seguintes "
        "hiperparâmetros:"
    )
    doc.add_paragraph("Função de perda: BCEWithLogitsLoss (binary "
                      "cross-entropy combinada com sigmoid, mais estável "
                      "numericamente que aplicar sigmoid + BCELoss "
                      "separadamente);", style="List Bullet")
    doc.add_paragraph("Otimizador: Adam com taxa de aprendizagem inicial "
                      "1×10⁻³ e parâmetros default para β₁ e β₂;",
                      style="List Bullet")
    doc.add_paragraph("Tamanho do batch: 8 (treino e teste);",
                      style="List Bullet")
    doc.add_paragraph("Número de épocas: 50;", style="List Bullet")
    doc.add_paragraph("Dispositivo: MPS (Apple Metal);",
                      style="List Bullet")
    doc.add_paragraph("Seed: 42 (PyTorch e Python random);",
                      style="List Bullet")
    doc.add_paragraph(
        "Em cada época, o modelo é avaliado também no conjunto de teste e "
        "as métricas (loss e IoU médios em treino e teste, mais o tempo de "
        "execução) são gravadas em results/metrics/training_log.csv. O "
        "checkpoint correspondente ao melhor IoU em teste é guardado em "
        "results/checkpoints/best.pt."
    )
    add_code_screenshot(doc, "train",
                        "Loop principal de treino e avaliação por época "
                        "(src/train.py).",
                        fig_counter=fig_counter)

    # 3.5 Métricas
    add_heading(doc, "3.5. Métricas", level=2)
    doc.add_paragraph(
        "A métrica principal é o índice de Jaccard, também conhecido como "
        "Intersection over Union (IoU). Para máscaras binárias previstas "
        "(P) e verdadeiras (G), define-se como:"
    )
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("IoU = |P ∩ G| / |P ∪ G|")
    r.italic = True
    r.font.size = Pt(13)
    doc.add_paragraph(
        "ou seja, a razão entre a área correctamente prevista como "
        "inundada e a união entre a área prevista e a verdadeira. Toma "
        "valores entre 0 (nenhuma sobreposição) e 1 (segmentação perfeita)."
    )
    doc.add_paragraph(
        "No código, calcula-se ao nível de cada imagem do batch e devolve-se "
        "a média sobre o batch, evitando que imagens grandes dominem o cálculo."
    )
    add_code_screenshot(doc, "metrics",
                        "Cálculo do índice de Jaccard binário (src/metrics.py).",
                        fig_counter=fig_counter)

    add_page_break(doc)

    # ============ 4. RESULTADOS ============
    add_heading(doc, "4. Resultados", level=1)

    add_heading(doc, "4.1. Função de perda", level=2)
    doc.add_paragraph(
        "A Figura abaixo mostra a evolução da função de perda BCEWithLogits "
        "ao longo das 50 épocas, separadamente para treino e teste."
    )
    add_figure(doc, FIG_DIR / "loss_curve.png",
               "Função de perda em função da época, para treino (azul) e "
               "teste (vermelho).",
               width_cm=15.0, fig_counter=fig_counter)
    doc.add_paragraph(
        "A loss em teste arranca em 1,13 (modelo essencialmente aleatório) e "
        "desce abruptamente nos primeiros três epochs, estabilizando em "
        "torno de 0,30. A partir dessa fase observa-se uma oscilação "
        "moderada — comportamento esperado dada a pequena dimensão do "
        "conjunto de teste (apenas 8 batches por época). A loss em treino "
        "continua a descer suavemente até 0,255, indicando que o modelo está "
        "ainda a refinar os limites das suas predições."
    )

    add_heading(doc, "4.2. Índice de Jaccard (IoU)", level=2)
    add_figure(doc, FIG_DIR / "iou_curve.png",
               "Índice de Jaccard em função da época, para treino e teste. "
               "A linha tracejada cinza marca o melhor IoU registado.",
               width_cm=15.0, fig_counter=fig_counter)
    doc.add_paragraph(
        "O IoU em teste sobe de 0,43 na primeira época para um pico de "
        "0,7225 na época 49, com tendência claramente crescente ao longo de "
        "todo o treino. A curva de teste segue a curva de treino com um gap "
        "consistentemente inferior a 5 pontos percentuais — sinal de que o "
        "modelo está a generalizar bem e não está a sobreajustar."
    )

    add_heading(doc, "4.3. Métricas finais", level=2)
    add_metrics_table(doc, table_counter)

    add_heading(doc, "4.4. Visualização qualitativa de predições", level=2)
    doc.add_paragraph(
        "Para complementar a avaliação quantitativa, são apresentadas "
        "predições do melhor modelo (carregado de best.pt) sobre seis "
        "amostras escolhidas do conjunto de teste."
    )
    add_figure(doc, FIG_DIR / "predictions.png",
               "Predições do melhor modelo. Esquerda: imagem original. "
               "Centro: máscara verdadeira. Direita: predição do modelo "
               "com IoU individual indicado.",
               width_cm=11.5, fig_counter=fig_counter)

    add_heading(doc, "4.5. Discussão", level=2)
    doc.add_paragraph(
        "A maioria das predições segue de muito perto a forma das máscaras "
        "verdadeiras, com IoU individual frequentemente acima de 0,75 "
        "(ex.: imagens 1023, 1047 e 3093). Em cenas com grande corpo de "
        "água contínuo, como rios visíveis ou planícies submersas, o modelo "
        "produz fronteiras suaves e segmentações praticamente coladas à "
        "máscara verdadeira."
    )
    doc.add_paragraph(
        "A imagem 2033 destaca-se negativamente, com IoU de apenas 0,031. "
        "A inspeção visual sugere tratar-se de uma cena urbana com várias "
        "zonas pequenas e dispersas de inundação, próximas de elementos "
        "construídos — um regime sub-representado no conjunto de treino, "
        "que é dominado por cenas com grandes massas contínuas de água. "
        "Este tipo de erro é típico em datasets pequenos e variados, e "
        "poderia ser mitigado com data augmentation espacial, treino mais "
        "longo ou recurso a um encoder pré-treinado em ImageNet."
    )

    add_page_break(doc)

    # ============ 5. CONCLUSÕES ============
    add_heading(doc, "5. Conclusões", level=1)
    doc.add_paragraph(
        "Foi implementada com sucesso uma pipeline completa de segmentação "
        "semântica binária para deteção de zonas inundadas, baseada na "
        "arquitetura U-Net e treinada do zero em PyTorch. O modelo final "
        "atinge um índice de Jaccard de 0,7225 no conjunto de teste, valor "
        "que se considera bom para um conjunto de dados de apenas 290 "
        "imagens, sem pré-treino, sem data augmentation e com 50 épocas."
    )
    doc.add_paragraph(
        "O desenho modular da solução — sete ficheiros Python independentes "
        "e validados sequencialmente — facilita a manutenção, a reprodução "
        "e a extensão futura do trabalho. A escolha de seed fixa, "
        "persistência do split em ficheiro e gravação de métricas e "
        "checkpoints garante reprodutibilidade total."
    )
    doc.add_paragraph(
        "Como linhas de melhoria identificam-se: (i) introdução de data "
        "augmentation (rotações, flips, brilho/contraste) para reforçar a "
        "robustez em regimes pouco representados, como cenas urbanas; "
        "(ii) substituição do encoder por um backbone pré-treinado "
        "(ResNet-34/50) com transferência de aprendizagem; (iii) "
        "adopção de Dice Loss ou loss combinada (BCE + Dice) para melhor "
        "lidar com classes parcialmente desbalanceadas; e (iv) treino "
        "mais longo com agendamento de taxa de aprendizagem (cosine "
        "annealing) e early stopping baseado no IoU de teste."
    )

    # ============ 6. REFERÊNCIAS ============
    add_heading(doc, "6. Referências", level=1)
    doc.add_paragraph(
        "Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: "
        "Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015."
    )
    doc.add_paragraph(
        "Karim, F. (2022). Flood Area Segmentation [Dataset]. Kaggle. "
        "https://www.kaggle.com/datasets/faizalkarim/flood-area-segmentation"
    )
    doc.add_paragraph(
        "Paszke, A. et al. (2019). PyTorch: An Imperative Style, "
        "High-Performance Deep Learning Library. NeurIPS 2019."
    )
    doc.add_paragraph(
        "Apple Inc. (2024). Metal Performance Shaders documentation. "
        "https://developer.apple.com/documentation/metalperformanceshaders"
    )

    # ============ ANEXOS ============
    add_page_break(doc)
    add_heading(doc, "Anexo A — Estrutura do projeto", level=1)
    structure = (
        "Segmentacao-de-areas-inundadas/\n"
        "├── data/\n"
        "│   ├── Image/                  (290 fotos .jpg — não versionado)\n"
        "│   ├── Mask/                   (290 máscaras .png — não versionado)\n"
        "│   ├── metadata.csv\n"
        "│   └── split.json              (split treino/teste reprodutível)\n"
        "├── docs/\n"
        "│   └── Relatorio_Deteccao_Zonas_Inundadas.docx\n"
        "├── results/\n"
        "│   ├── checkpoints/            (best.pt, last.pt — não versionado)\n"
        "│   ├── code_images/            (screenshots de cada ficheiro .py)\n"
        "│   ├── figures/                (loss_curve, iou_curve, predictions, ...)\n"
        "│   └── metrics/                (training_log.csv, train.log)\n"
        "├── src/\n"
        "│   ├── check_setup.py          (Módulo 1)\n"
        "│   ├── dataset.py              (Módulo 2)\n"
        "│   ├── split.py                (Módulo 3)\n"
        "│   ├── model.py                (Módulo 4)\n"
        "│   ├── metrics.py              (Módulo 5)\n"
        "│   ├── train.py                (Módulo 5)\n"
        "│   ├── evaluate.py             (Módulo 6)\n"
        "│   ├── codeshots.py            (auxiliar p/ relatório)\n"
        "│   └── build_report.py         (Módulo 7)\n"
        "├── requirements.txt\n"
        "├── README.md\n"
        "└── .gitignore\n"
    )
    p = doc.add_paragraph()
    r = p.add_run(structure)
    r.font.name = "Menlo"
    r.font.size = Pt(9)

    add_heading(doc, "Anexo B — Verificação de setup", level=1)
    doc.add_paragraph(
        "Antes de iniciar o desenvolvimento, foi corrido o script de "
        "verificação que confirma versões, dispositivo de cálculo e "
        "integridade do dataset. O output desse script está reproduzido "
        "abaixo. A figura seguinte mostra o código correspondente."
    )
    p = doc.add_paragraph()
    r = p.add_run(
        "PyTorch: 2.11.0\n"
        "Dispositivo selecionado: mps\n"
        "Imagens: 290 | Máscaras: 290\n"
        "Imagens sem máscara: 0\n"
        "Máscaras sem imagem: 0\n"
        "Tensor de teste em mps: shape=(1, 3, 256, 256) dtype=torch.float32\n"
        "Setup OK ✓"
    )
    r.font.name = "Menlo"
    r.font.size = Pt(10)
    add_code_screenshot(doc, "check_setup",
                        "Script de verificação inicial (src/check_setup.py).",
                        fig_counter=fig_counter)

    add_heading(doc, "Anexo C — Avaliação", level=1)
    doc.add_paragraph(
        "A figura seguinte mostra o código que gera os gráficos finais e "
        "as predições visuais a partir do checkpoint best.pt."
    )
    add_code_screenshot(doc, "evaluate",
                        "Script de avaliação e geração de gráficos "
                        "(src/evaluate.py).",
                        fig_counter=fig_counter)

    add_heading(doc, "Anexo D — Repositório", level=1)
    p = doc.add_paragraph(
        "Todo o código deste trabalho está disponível publicamente em:"
    )
    p = doc.add_paragraph()
    r = p.add_run(GITHUB_URL)
    r.font.name = "Menlo"
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_PATH)
    print(f"Relatório guardado em: {OUT_PATH.relative_to(ROOT)}")
    print(f"Tamanho: {OUT_PATH.stat().st_size/1024:.1f} KB")


if __name__ == "__main__":
    build()
