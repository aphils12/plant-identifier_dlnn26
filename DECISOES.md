# Registo de decisões

Uma entrada por decisão, com o código do [roadmap](https://claude.ai/artifact/GZKvb4BC4n3HCWbRpXnCjW) (D0.1, D1.5, …). Serve de base ao relatório e à defesa oral: cada pessoa tem de saber explicar o porquê de cada escolha.

Para acrescentar uma decisão, copiar o modelo:

```markdown
### Dx.y Título
- **Decisão:** o que foi escolhido.
- **Alternativas:** o que ficou de fora.
- **Porquê:** os argumentos, com números sempre que possível.
- **No código:** ficheiro ou notebook onde a decisão está aplicada.
- **Estado:** fechada a dd/mm, ou por fechar.
```

---

## Fase 0 · Arranque e organização

### D0.1 Onde vive o código
- **Decisão:** GitHub + Google Colab.
- **Alternativas:** pasta partilhada no Drive ou OneDrive; Kaggle Notebooks.
- **Porquê:** o histórico de commits mostra o contributo de cada pessoa, o que conta porque a nota é individual. O Colab abre os notebooks diretamente do GitHub.
- **Estado:** fechada a 22/11.

### D0.2 Framework
- **Decisão:** TensorFlow 2 / Keras.
- **Alternativas:** PyTorch.
- **Porquê:** é a framework das aulas e dos labs (callbacks, CNN, Grad-CAM), por isso reaproveitamos o material da cadeira.
- **Estado:** fechada a 22/11.

### D0.3 Onde treinar
- **Decisão:** Google Colab (GPU T4), com os dados num zip no Drive partilhado.
- **Alternativas:** Kaggle Notebooks; computadores pessoais.
- **Porquê:** GPU gratuita. As imagens são copiadas do zip para o disco do Colab no início de cada sessão, porque o Drive é muito lento a ler milhares de ficheiros pequenos. Todos usam a mesma versão do runtime (2026.10), para os resultados serem comparáveis.
- **No código:** primeira célula de cada notebook; `src/config.py`.
- **Estado:** fechada a 29/11.

### D0.4 Ritmo de trabalho
- **Decisão:** reunião semanal de 30 minutos online, mais chat.
- **Estado:** fechada a 22/11.

## Fase 1 · Âmbito, dados e métricas

### D1.1 e D1.2 Tarefa e problema
- **Decisão:** classificação de imagens. Input: fotografia de uma planta. Output: a espécie e as 5 mais prováveis.
- **Alternativas:** séries temporais, texto, regressão tabular.
- **Porquê:** problema real (identificação no terreno por não especialistas, monitorização da biodiversidade) que usa o que foi dado nas aulas: CNN, transfer learning e Grad-CAM.
- **No código:** `report/01_definicao_tarefa.md`.
- **Estado:** fechada a 22/11.

### D1.3 e D1.6 Origem dos dados e dataset
- **Decisão:** Pl@ntNet-300K v2 (Zenodo, registo 10419064), em bruto.
- **Alternativas:** dataset pré-processado do Kaggle; Oxford 102 Flowers; exportação própria do iNaturalist ou GBIF.
- **Porquê:** um dataset pré-processado obrigaria a comparar com soluções existentes. O Oxford Flowers está muito estudado e tem resultados perto do máximo. O Pl@ntNet-300K tem fotografias reais de utilizadores, o split oficial, metadados por imagem (órgão, autor, observação) e resultados publicados para comparar.
- **No código:** `notebooks/00_download_data.ipynb` (download só das 20 espécies, a partir do zip remoto de 41,8 GB).
- **Estado:** fechadas a 22/11 e 29/11.

### D1.5 Âmbito: quantas e que espécies
- **Decisão:** 20 espécies em 10 pares do mesmo género.
- **Alternativas:** 30 a 50 espécies, mantendo o desequilíbrio (a opção sugerida no roadmap); espécies de um contexto concreto; as 1 000 espécies.
- **Porquê:**
  1. **Avaliação fiável:** cada espécie precisa de pelo menos 100 fotografias na validação e no teste, para a F1 por espécie e a matriz de confusão serem fiáveis.
  2. **Treino suficiente:** cada espécie precisa de perto de 1 000 fotografias de treino.
  3. **Recursos:** tem de caber no Colab gratuito. O subconjunto ocupa 4,7 GB, contra os 41,8 GB do dataset completo.
  4. **Análise de erros:** os pares do mesmo género permitem medir quantos erros acontecem entre espécies parecidas.
- **Critério reproduzível:**
  1. Excluir as classes `spp.`, os nomes repetidos e os géneros que têm uma classe `spp.`.
  2. Contar só as fotografias de flor, folha, fruto, planta inteira e casca.
  3. Manter as espécies com pelo menos 100 fotografias na validação e no teste. Ficam 71 espécies.
  4. Destas, só **10 géneros têm 2 ou mais espécies**. Em cada um, escolhem-se as 2 espécies com mais fotografias de treino.

  O critério dá exatamente as 20 espécies, sem escolhas à mão. Nem foi preciso fixar o número 20: é o que o critério produz.

  O mínimo de 100 fotos é o que controla o número de pares:

  | Mínimo de fotos na validação e no teste | 50 | 75 | **100** | 150 | 200 |
  |---|---|---|---|---|---|
  | Pares | 19 | 16 | **10** | 8 | 7 |

  Com um mínimo mais baixo há mais espécies, mas a F1 por espécie fica menos fiável. Com um mínimo mais alto ficam poucas espécies para a tarefa.
- **No código:** `src/data.py` (`select_species`). A análise completa está em `notebooks/01a_metadata_exploration.ipynb`, secção 5. `python -m src.data` reconstrói o `data/selection.csv` e confirma que é igual ao que está no repositório.
- **Estado:** fechada a 29/11.

### Decisões associadas à D1.5

| Tema | Decisão | Porquê |
|---|---|---|
| Limpeza | Excluir as classes `spp.`, os nomes repetidos e os géneros com classe `spp.` | *Lavandula spp.* e *Pelargonium spp.* sobrepõem-se às outras espécies desses géneros |
| Treino | Até 1 000 fotografias por espécie (seed 42) | Treino quase equilibrado (19 885 fotos). Só *Cucurbita maxima* fica abaixo (885) |
| Órgãos | Flor, folha, fruto, planta inteira e casca. Excluir `other`, `branch`, `scan` e `none` | Na análise de erros só se compara flor com folha: no teste há 4 643 fotografias de flor e 2 350 de folha, mas só 144 de fruto, 77 de planta inteira e 36 de casca |
| Fundos (tarefa 1.6) | Verificar com Grad-CAM, na fase 4, se a rede olha para a planta ou para o fundo | Numa amostra de 100 fotos de treino (5 por espécie), o fundo domina em 33 e há várias plantas em 13. O fundo domina mais nas fotos de flor (39%) do que nas de folha (26%), e no par *Petrosedum* (7 de 10). Possíveis atalhos: 7 de 10 *Tradescantia* em vaso ou dentro de casa, e os 3 frutos de *Cucurbita* fotografados dentro de casa (`01_exploration`, `results/tables/background_check.csv`) |
| Avaliação | Teste completo e teste só com fotógrafos novos | 10,6% das fotografias de teste são de pessoas que também têm fotografias da mesma espécie no treino (até 23,4% em *Cucurbita maxima*) |

### Fuga de dados (leakage)

Verificado em `src/data.py` e em `notebooks/01a_metadata_exploration.ipynb` (secção 6, "Data leakage").

| Verificação | Resultado |
|---|---|
| A mesma imagem em dois splits | 0 |
| A mesma observação (a mesma planta, no mesmo momento) em dois splits | 0. Cada observação tem uma só imagem. |
| Estatísticas calculadas com todos os dados | Não há: os píxeis só são divididos por 255. |
| Augmentation fora do treino | Não: as camadas `Random*` só atuam no treino. |
| Teste usado durante o desenvolvimento | Não. A verificação dos fundos também usou só fotos de treino. |
| Fotos de alguém que fotografou a mesma espécie no treino | 11,2% na validação e 10,6% no teste. É uma fuga parcial: pode ser a mesma planta ou o mesmo sítio noutro dia, com a mesma câmara. |

- **Decisão:** não há leakage estrito. Para a fuga parcial, o teste é avaliado em todas as fotos e só nas fotos de fotógrafos novos, e a diferença entra na análise de erros.
- **Validação:** é usada pelos callbacks e para comparar modelos, por isso os seus números servem só para escolher o modelo (a "fuga de informação" da aula da W3). O resultado final é o do teste, medido uma vez.
- **Escolha das espécies:** a regra usa o número de fotos da validação e do teste, mas não o seu conteúdo nem o desempenho de nenhum modelo, por isso não é leakage.

### D1.4 Métrica principal
- **Proposta:** macro-F1, com top-1 e top-5 accuracy; tempo de inferência e número de parâmetros como métricas secundárias.
- **Porquê:** a validação e o teste não são equilibrados (de 111 a 766 fotografias de teste por espécie), e a accuracy seria dominada pelas espécies com mais fotografias. A macro-F1 dá o mesmo peso a cada espécie. A top-5 mede a utilidade real, porque as aplicações mostram uma lista de espécies prováveis. **Baseline de senso comum** (fluxo de trabalho da aula da W3): com 20 classes, escolher ao acaso dá 5% de accuracy e 25% de top-5. Qualquer modelo tem de ficar bem acima disto para mostrar que aprendeu.
- **No código:** `notebooks/02_baseline_cnn.ipynb` calcula a macro-F1, a accuracy, a top-5, a matriz de confusão e o tempo de inferência, e regista o número de parâmetros.
- **Estado:** por fechar.

## Fase 2 · Pipeline e baseline

As quatro decisões estão por fechar no roadmap. Para cada uma, indica-se o que o código faz neste momento.

### Alinhamento com as aulas (CNN, slides 92 a 108)

A baseline segue o exemplo de cães e gatos da aula. As diferenças que ficam têm justificação:

| Aula | Projeto | Porquê |
|---|---|---|
| `ImageDataGenerator` e `fit_generator` | `tf.data` e camadas `Random*` dentro do modelo | O `ImageDataGenerator` já não existe no Keras 3. Os próprios slides dizem para usar `fit` em vez de `fit_generator`. As camadas fazem as mesmas transformações e só atuam no treino. |
| `shear_range=0.2` | Sem shear | No `ImageDataGenerator` o valor está em graus: 0,2° não tem efeito visível. |
| Saída `Dense(1, sigmoid)` e `binary_crossentropy` | `Dense(20, softmax)` e `sparse_categorical_crossentropy` | 20 classes em vez de 2, e as etiquetas são inteiros de 0 a 19. |
| 30 a 100 épocas fixas | Até 100 épocas, com `EarlyStopping`, `ModelCheckpoint` e `ReduceLROnPlateau` | Os callbacks da aula da W3: evita treinar duas vezes para descobrir o número de épocas. |
| Pastas `train/validation/test` por classe | Lista `data/selection.csv` com o caminho de cada imagem | Permite filtrar por órgão e manter o split oficial sem copiar imagens. |

Tudo o resto é igual à aula: 150 × 150, Conv 32-64-128-128 com MaxPooling, Flatten, Dropout(0,5), Dense(512), RMSprop com learning rate 1e-4, rotação de 40°, deslocamentos e zoom de 0,2, e flip horizontal.

### Resultados na validação

| Modelo | Resolução | Parâmetros | Épocas | Accuracy | Macro-F1 | Top-5 | ms por imagem |
|---|---|---|---|---|---|---|---|
| `baseline_cnn`: 5 convoluções, sem Dense(512), RMSprop 1e-3, augmentation leve | 180 | 1,23 M | 33 | 0,713 | 0,662 | 0,947 | 0,39 |
| `class_cnn_noreg`: igual à aula, sem augmentation nem Dropout | 150 | 3,46 M | 20 (melhor: 10) | 0,548 | 0,486 | 0,884 | 0,39 |
| `class_cnn` com `ReduceLROnPlateau` (corrida de 30/11) | 150 | 3,46 M | 45 | 0,560 | 0,505 | 0,885 | 0,26 |
| `class_cnn`: igual à aula, learning rate fixo | 150 | 3,46 M | 58 | 0,634 | 0,579 | 0,912 | 0,29 |

Na `baseline_cnn`, 32,6% dos erros são com a outra espécie do mesmo género, cerca de 6 vezes mais do que o acaso daria (1 em 19, ou seja, 5,3%). As espécies com pior F1 são *Cucurbita maxima* (0,32), *Calendula arvensis* (0,39), *Petrosedum rupestre* (0,40) e *Cucurbita pepo* (0,41). Acerta 81% das fotos de flor e 54% das de folha. O learning rate de 1e-3 era alto: a validação oscilou nas primeiras 15 épocas, e o `ReduceLROnPlateau` baixou-o cinco vezes.

Sem augmentation nem Dropout (`class_cnn_noreg`), a rede sobreajusta como no exemplo da aula: a accuracy de treino chega a 95% e a de validação fica nos 54%, e a perda de validação volta a subir a partir da época 10 (`results/figures/class_cnn_noreg_*.png`).

Com augmentation e Dropout (`class_cnn`), o sobreajuste desaparece: as curvas de treino e validação ficam juntas. Mas, com o `ReduceLROnPlateau`, o learning rate desceu de 1e-4 para 7,8e-7 e a rede parou nos 56%, ainda a aprender (`results/figures/class_cnn_reducelr_*.png`). Como na aula, as corridas `class_cnn` passam a usar o learning rate fixo de 1e-4 e o `EarlyStopping` com paciência de 15, porque com augmentation a rede precisa de mais épocas.

Com o learning rate fixo, o `class_cnn` chegou a 0,634 de accuracy e 0,579 de macro-F1, e as curvas de treino e validação continuam juntas (63% e 62%): não sobreajusta, mas ainda está a aprender quando o `EarlyStopping` para, porque a validação oscila muito. As três corridas mostram o compromisso entre sobreajuste e subajuste:

| Corrida | Regularização | Treino / validação | Macro-F1 | Diagnóstico |
|---|---|---|---|---|
| `class_cnn_noreg` | Nenhuma | 95% / 54% | 0,486 | Sobreajuste |
| `class_cnn` | Forte (a da aula) e learning rate 1e-4 | 63% / 63% | 0,579 | Subajuste: aprende devagar |
| `baseline_cnn` | Leve e learning rate 1e-3 | 78% / 71% | 0,662 | O melhor equilíbrio |

A regularização da aula foi pensada para 2 000 imagens de cães e gatos. Com 20 000 imagens, há menos risco de sobreajuste, e uma augmentation mais leve com um learning rate maior dá melhor resultado. A `class_cnn_noreg` não precisa de ser repetida sem o `ReduceLROnPlateau`: a melhor época foi a 10, antes de o learning rate ter sido reduzido.

**Proposta:** a `baseline_cnn` fica como a CNN de raiz de referência para comparar com os modelos pré-treinados da fase 3.

### D2.1 Divisão treino / validação / teste
- **No código:** split oficial, filtrado às 20 espécies (a opção sugerida). Verificado em `src/data.py`: nenhuma imagem e nenhuma observação (`PN_observation_id`) aparece em dois splits. O teste só se usa uma vez, no fim.
- **Estado:** por fechar.

### D2.2 Data augmentation
- **No código:** as transformações da aula (rotação de 40°, deslocamentos e zoom de 0,2, flip horizontal), em camadas Keras, só no treino. Para mostrar o efeito, a mesma rede é treinada também sem augmentation (`regularize = False`), como na aula.
- **Estado:** por fechar.

### D2.3 Baseline
- **No código:** a CNN da aula, com 4 blocos convolucionais e Dense(512). O roadmap sugeria 2 a 3 blocos, mas seguir a rede da aula permite comparar com o que foi dado e justificar cada camada.
- **Estado:** por fechar.

### D2.4 Resolução das imagens
- **Proposta:** 150 × 150 nas CNN de raiz, como na aula; 224 × 224 nos modelos pré-treinados, a entrada nativa da VGG16 e a usada no `GRAD_CAM.py` da aula; no modelo final, comparar 150 com 224 para mostrar o compromisso entre accuracy e eficiência.
- **No código:** 150 × 150 no `02_baseline_cnn`. O `IMG_SIZE = 224` do `src/config.py` fica para os modelos pré-treinados.
- **Estado:** por fechar.


## Fase 5 · Relatório e entrega

### Língua do relatório
- **Decisão:** inglês.
- **Porquê:** o enunciado e as aulas estão em inglês, e um dos critérios de avaliação é *"quality of the report and language adequacy"*. Os notebooks e o código já estão em inglês.
- **Regras do enunciado:** no máximo 5 páginas (Arial 11). Os anexos **não são considerados**, por isso tudo o que conta tem de caber nas 5 páginas. Não é preciso explicar o que é uma CNN. Um só zip com o número do grupo (por exemplo, `GROUP 4.zip`).

### Entrega e defesa (verificado no Moodle a 30/11)
- **Entrega:** no Turnitin, atividade **"Second Epoch Exam - Deliverables"** (secção General). Fecha a **19/12/2026 às 00:00**, ou seja, no fim do dia 18/12. O zip leva o **relatório em PDF**, o código-fonte e o link do dataset.
- **Duas atividades Turnitin:** há também uma "Second Epoch - Project" na semana de 14 a 20/12, que parece vir do ano anterior (começa em 2025). A da secção General parece a atual. O grupo decidiu confirmar perto da entrega (cerca de 15/12), porque o professor ainda pode rever as atividades. Por segurança, o zip leva o relatório em PDF, o código e o link do dataset, o que cumpre as duas.
- **Defesa oral:** **4 de janeiro de 2027, a partir das 18:00, no Microsoft Teams** (anúncio de 25/11). O horário de cada grupo sai até ao fim de dezembro. Não há informação sobre a duração nem o formato.
- **Grupos:** finais desde 9/11 (`EDSA_Groups_DLNN.xlsx`), sem alterações possíveis.
- O Moodle não diz nada sobre a língua, as páginas ou os anexos: essas regras vêm só do enunciado.
- **No relatório:** `report/01_task_definition.md` (rascunho da 1.1, em inglês).
- **Estado:** fechada a 30/11.
---

## Perguntas da defesa: onde está cada justificação

Preparação para a defesa oral: cada pergunta provável e o sítio onde a resposta está justificada. `01a` é o `notebooks/01a_metadata_exploration.ipynb`, e "Conclusions" são as células de conclusões de cada secção.

| # | Pergunta | Resposta curta | Onde |
|---|---|---|---|
| 1 | Porquê o split oficial, e não 70/15/15? | Compara com os resultados publicados e já evita o leakage entre observações. Com 10%, cada espécie tem ≥ 111 fotos de teste. | `01a`, secção 1 |
| 2 | O que é a cauda longa? | Os 20% de espécies com mais fotos têm 89,3% das fotos; a mediana é de 28. | `01a`, secção 2 |
| 3 | 20 espécies não torna o problema fácil? | As 1 000 não cabem (41,8 GB, muitas com < 100 fotos). Os pares do mesmo género tornam-no difícil: 32,6% dos erros são com a espécie irmã. | `01a`, secções 2 e 5; D1.5; resultados da fase 2 |
| 4 | Porque se mantém a casca, com tão poucas fotos? | O critério é ser uma parte real da planta, não o número de fotos. | `01a`, secção 3 |
| 5 | O que é uma observação? | Uma planta fotografada por alguém num momento. Nenhuma aparece em dois splits. | `01a`, secções 1 e 6 (Data leakage) |
| 6 | Porque se excluem as classes `spp.`? | São só um género e sobrepõem-se às espécies verdadeiras. | `01a`, secção 4.1 |
| 7 | Porque se excluem os nomes repetidos? | Mesmo nome, classes diferentes: os erros entre elas não seriam reais. | `01a`, secção 4.1 |
| 8 | Porque é um problema o mesmo fotógrafo? | Mesma planta, sítio ou câmara: o teste fica otimista. São 10,6% no nosso teste. | `01a`, secções 4.2 e 6; "Fuga de dados" |
| 9 | Há fotógrafos dominantes? | No dataset, em 95 espécies; nas nossas 20, nenhum (máximo de 2%). | `01a`, secções 4.3 e 6 |
| 10 | As licenças têm implicações? | Uso académico permitido; é obrigatório citar o dataset. | `01a`, secção 4.4 |
| 11 | Como chegaram às 20 espécies? | Regra em 4 passos, sem escolhas à mão; reproduz o `selection.csv`. | `01a`, secção 5; `src/data.py`; D1.5 |
| 12 | Porquê o mínimo de 100 fotos? | 50 → 19 pares mas F1 pouco fiável; 200 → 7 pares. | `01a`, secção 5; D1.5 |
| 13 | Porquê pares do mesmo género? | Medem os erros entre espécies parecidas: 32,6% contra 5,3% ao acaso. | `01a`, secção 5; resultados da fase 2 |
| 14 | O limite de 1 000 fotos deita dados fora? | Sim, de propósito: sem ele, 6 117 contra 885 fotos; com ele, 1,13 vezes. | `01a`, secção 6 |
| 15 | Porquê a macro-F1 e não a accuracy? | O teste tem de 111 a 766 fotos por espécie; a macro-F1 dá o mesmo peso a todas. | `01a`, secção 6; D1.4 |
| 16 | O que é o órgão como atalho? | *T. zebrina* tem 95% de fotos de folha; a rede acerta 81% em flor e 54% em folha. | `01a`, secção 6; resultados da fase 2 |
| 17 | Há leakage? | Não estrito; há a fuga parcial do mesmo fotógrafo, tratada no teste. | `01a`, Data leakage; "Fuga de dados" |
| 18 | Porque não reportam o valor da validação? | A validação foi usada para escolher o modelo; o resultado final é o do teste. | `01a`, Data leakage; "Fuga de dados" |
| 19 | A regra das espécies olha para o teste? | Só para o número de fotos, não para o conteúdo nem para resultados. | `01a`, secção 5; "Fuga de dados" |
| 20 | Qual é a baseline de senso comum? | 5% de accuracy e 25% de top-5 ao acaso; a CNN de raiz chega a 71% e 95%. | D1.4; `02_baseline_cnn`, "Results on validation" |
| 21 | O que é que os metadados não mostram? | O conteúdo das imagens: o fundo domina em 33 de 100 fotos. | `01a`, Summary; `01_exploration`; "Fundos" |
| 22 | A mensagem principal da exploração? | Cauda longa e etiquetas sobrepostas → regra objetiva, 20 espécies em pares, treino equilibrado, teste sem leakage estrito, macro-F1. | `01a`, Summary |
| 23 | Reduzir para 150 px não deita fora o detalhe? | Sim, por velocidade, como na aula; a comparação 150 vs. 224 mede quanto custa. | `01_exploration`, Image sizes; D2.4 |
| 24 | Tornar quadradas fotos 3:4 não as deforma? | Ligeiramente, mas da mesma forma em todos os splits; cortar podia cortar a planta. | `01_exploration`, Image sizes |
| 25 | E as etiquetas de órgão erradas? | O modelo não usa o órgão; só entra na comparação flor vs. folha, com milhares de fotos. | `01_exploration`, Some examples |
| 26 | 100 fotos à vista não é pouco e subjetivo? | É uma amostra para detetar riscos, com critério fixado antes; o Grad-CAM confirma. | `01_exploration`, Backgrounds |
| 27 | Porquê só fotos de treino na verificação dos fundos? | O teste só se olha uma vez, no fim, para nenhuma decisão depender dele. | `01_exploration`, Backgrounds |
| 28 | Porque são as espécies raras as mais difíceis? | Não é o treino (equilibrado); hipóteses: mais variadas, pares parecidos, órgãos misturados, F1 mais instável. | `01_exploration`, Summary |
| 29 | A *C. maxima* tem mais fotos do mesmo fotógrafo e é a pior. Contradição? | Não: é uma influência entre várias; o teste com fotógrafos novos vai mostrar. | `01_exploration`, Summary |
| 30 | Como provariam o atalho dos vasos? | Grad-CAM nas *Tradescantia* e accuracy com e sem vaso. | `01_exploration`, Backgrounds; fase 4 |
