# Identificação de espécies de plantas a partir de fotografias

Projeto da 2.ª época de **Deep Learning Neural Networks** (EDSA 2026/27, NOVA IMS), **Grupo 4**. 
Elementos: Ana Filipa Filipe; Ana Rita Carapinha; Inês Rodrigues; Madalena Lourenço; Nuno Pinto.

## Objetivo

Identificar a **espécie de uma planta a partir de uma fotografia** tirada em condições reais.

- **Input:** uma fotografia de uma planta (flor, folha, fruto, casca ou planta inteira).
- **Output:** a espécie prevista, entre as 20 espécies escolhidas (ver [Espécies](#as-20-espécies)).
- **Tipo de problema:** classificação de imagens com 20 classes.

## Dataset

**Pl@ntNet-300K** (Garcin et al., NeurIPS 2021 Datasets and Benchmarks): 306 087 fotografias de 1 000 espécies, tiradas pelos utilizadores da app Pl@ntNet, com split oficial em treino, validação e teste.

- Repositório: <https://github.com/plantnet/PlantNet-300K>
- Download (v2): <https://zenodo.org/records/10419064>
- Artigo: <https://openreview.net/forum?id=eLYinD0TtIt>

Os dados **não** ficam no repositório. As instruções de download estão em [`data/README.md`](data/README.md). Cada imagem tem a licença e o autor nos metadados, e o dataset tem de ser citado no relatório.

## Decisões (22/11/2026)

Tomadas depois de rever os metadados do dataset. A exploração completa está no [Explorador Pl@ntNet-300K](https://claude.ai/artifact/9nGUrwgrk4SbpkEgSeS6nr). As alternativas e a justificação de cada decisão estão em [`DECISOES.md`](DECISOES.md).

| Tema | Decisão | Porquê, segundo os dados |
|---|---|---|
| Espécies | **20 espécies em 10 pares do mesmo género** (ver tabela abaixo). Critério: as 2 espécies com mais fotos de treino em cada género com pelo menos 2 espécies que tenham ≥ 100 fotos na validação e no teste (`src/data.py`) | Há pares difíceis e pares fáceis, o que mostra se a rede erra sobretudo entre espécies parecidas. Com ≥ 100 fotos, a F1 por espécie é fiável |
| Limpeza | Excluir as classes `spp.` e os nomes repetidos, e também os géneros que têm uma classe `spp.` | *Lavandula spp.* e *Pelargonium spp.* sobrepõem-se às outras espécies desses géneros |
| Treino | **Até 1 000 fotos por espécie** | Equilibra o treino (~20 000 fotos). Só *Cucurbita maxima* fica abaixo (885) |
| Métrica | **Macro-F1**, com accuracy e matriz de confusão | O teste não é equilibrado: tem de 111 a 766 fotos por espécie |
| Órgãos | Treinar com flor, folha, fruto, planta inteira e casca (excluir `other`, `branch`, `scan` e `none`). Na análise de erros, comparar só **flor vs. folha** | No teste há 4 643 fotos de flor, 2 350 de folha, 144 de fruto, 77 de planta inteira e 36 de casca. O órgão também está ligado à espécie (96% das fotos de *T. zebrina* são de folha) |
| Avaliação | Avaliar no **teste completo** e num **teste só com fotógrafos novos** | 10,6% das fotos de teste são de pessoas que também têm fotos da mesma espécie no treino usado (até 23,4% em *Cucurbita maxima*) |
| Split | Usar o split oficial sem alterações. O teste só é usado uma vez | Permite comparar com os resultados publicados |
| Download | Só as pastas das 20 espécies (~10 GB), extraídas do zip remoto | O Zenodo aceita downloads parciais (testado a 22/11) |
| Extensão | Deteção de espécies desconhecidas, opcional e só no fim | Só se o modelo base estiver pronto até ~11/12 |

### As 20 espécies

O `species_id` de cada espécie está entre parênteses.

| Género | Espécie A | Espécie B | Família |
|---|---|---|---|
| Cirsium | *Cirsium vulgare* (4) | *Cirsium arvense* (3) | Asteraceae |
| Trifolium | *Trifolium pratense* (112) | *Trifolium repens* (225) | Fabaceae |
| Lamium | *Lamium purpureum* (84) | *Lamium galeobdolon* (171) | Lamiaceae |
| Papaver | *Papaver rhoeas* (200) | *Papaver somniferum* (202) | Papaveraceae |
| Tradescantia | *Tradescantia pallida* (190) | *Tradescantia zebrina* (15) | Commelinaceae |
| Hypericum | *Hypericum perforatum* (11) | *Hypericum calycinum* (406) | Hypericaceae |
| Sedum | *Sedum album* (47) | *Sedum acre* (46) | Crassulaceae |
| Petrosedum | *Petrosedum sediforme* (60) | *Petrosedum rupestre* (186) | Crassulaceae |
| Calendula | *Calendula officinalis* (35) | *Calendula arvensis* (243) | Asteraceae |
| Cucurbita | *Cucurbita pepo* (310) | *Cucurbita maxima* (366) | Cucurbitaceae |

Os mesmos valores, prontos a usar no código:

```python
SPECIES = [4, 3, 112, 225, 84, 171, 200, 202, 190, 15, 11, 406, 47, 46, 60, 186, 35, 243, 310, 366]
TRAIN_CAP = 1000
ORGANS = ["flower", "leaf", "fruit", "habit", "bark"]
```

## Estrutura do repositório

```text
plant-identifier_dlnn26/
├── data/              # dados descarregados (fora do git; ver data/README.md)
├── notebooks/         # notebooks de exploração e de treino (Colab)
├── src/               # código partilhado
│   ├── config.py      #   caminhos (locais ou no Drive) e hiperparâmetros
│   ├── colab.py       #   setup() de uma sessão do Colab
│   ├── data.py        #   selection.csv e pipeline tf.data
│   ├── models.py      #   arquiteturas
│   ├── train.py       #   treino e callbacks
│   └── evaluate.py    #   métricas e matriz de confusão
├── models/            # pesos treinados (fora do git)
├── results/
│   ├── figures/       # gráficos para o relatório
│   └── tables/        # tabelas para o relatório
├── report/            # relatório (máx. 5 páginas, Arial 11)
├── requirements.txt   # dependências locais (TensorFlow/Keras, Python 3.12)
├── requirements-colab.txt # só o que falta no Colab
└── README.md
```

## Ambiente de trabalho

O código é escrito no computador de cada pessoa e o treino corre no **Google Colab**. O TensorFlow não usa a GPU nativamente no Windows, por isso no computador treinar é muito lento.

### No computador (editar código e explorar dados)

Pré-requisitos: **Python 3.12** e **Git**.

```bash
# 1. Clonar o repositório
git clone https://github.com/aphils12/plant-identifier_dlnn26.git
cd plant-identifier_dlnn26

# 2. Criar o ambiente virtual (só da primeira vez)
python -m venv .venv

# 3. Ativar o ambiente (sempre que se abre um terminal novo)
.venv\Scripts\activate          # Windows (PowerShell)
source .venv/bin/activate       # macOS / Linux

# 4. Instalar as dependências
python -m pip install --upgrade pip
pip install -r requirements.txt
```

No VS Code, escolher o interpretador `.venv` (`Ctrl+Shift+P` › *Python: Select Interpreter*). Nos notebooks, escolher o mesmo ambiente como kernel.

O PowerShell pode bloquear a ativação do ambiente. Nesse caso, correr uma vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### No Google Colab (treinar)

O código fica no GitHub, os ficheiros pesados ficam no Drive e o Colab só executa.

| O quê | Onde |
|---|---|
| Código (`src/`, notebooks) | GitHub |
| Subconjunto de dados (`plantnet20_v1.zip`, 4,7 GB, e `selection.csv`) | Drive: [`plantnet_dlnn26/`](https://drive.google.com/drive/folders/1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG) |
| Checkpoints, modelos, logs, figuras | Drive: `plantnet_dlnn26/` (`checkpoints/`, `models/`, `logs/`, `results/`) |
| Imagens durante o treino | Disco local da sessão (`/content/plantnet20`), copiadas do zip no início |

Os dados já estão na pasta do Drive (`plantnet20_v1.zip` e `selection.csv`). A pasta está partilhada com os 5 como editor e o espaço conta na quota de quem a criou.

**Uma vez por pessoa**

1. Abrir a [pasta do grupo](https://drive.google.com/drive/folders/1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG), clicar no nome dela › *Organizar* › *Adicionar atalho* › "O meu Drive". O código encontra a pasta pelo ID (`DRIVE_FOLDER_ID` em [`src/config.py`](src/config.py)). Quem a criou não precisa de atalho.

**Em cada experiência**

2. Abrir [`notebooks/modelo_treino.ipynb`](notebooks/modelo_treino.ipynb) no Colab (`File > Open notebook > GitHub`) e guardar uma cópia com o nome `notebooks/<tarefa>_<nome>.ipynb` (`File > Save a copy in GitHub`). Cada pessoa trabalha só nos seus notebooks.
3. `Runtime > Change runtime type > T4 GPU` e correr as células por ordem. A primeira célula monta o Drive, clona ou atualiza o repositório e instala o [`requirements-colab.txt`](requirements-colab.txt). A segunda chama `src.colab.setup()`, que verifica a GPU, fixa as seeds, copia e descompacta os dados no disco local (~2–4 min, uma vez por sessão) e liga a mixed precision.
4. Se a sessão cair, voltar a correr o notebook com o **mesmo** `RUN_NAME`: o `BackupAndRestore` continua da última época. Para uma experiência nova, usar um `RUN_NAME` novo.

Regras:

- **Não instalar `tensorflow` nem `keras` no Colab** (nem o `requirements.txt` completo): usam-se as versões do Colab, que já trazem suporte para a GPU. As versões usadas ficam impressas no início de cada notebook.
- Mudanças ao `src/` fazem-se no computador, com commit e push. No Colab, voltar a correr a primeira célula (`git pull`) e depois `Runtime > Restart session`.
- As figuras e tabelas finais para o relatório passam de `plantnet_dlnn26/results/` no Drive para `results/` no repositório.
- Se a quota de GPU do Colab acabar: Kaggle Notebooks (~30 h de GPU por semana), carregando o mesmo `plantnet20.zip` como dataset privado.

## Entrega

- **Prazo:** 18 de dezembro de 2026, no Moodle (Turnitin).
- **Ficheiro:** um único `GROUP 4.zip` com o código, o link do dataset e o relatório.
- Preencher também o Excel do docente com os dados do grupo.
