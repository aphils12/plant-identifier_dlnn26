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

### D1.4 Métrica principal
- **Proposta:** macro-F1, com top-1 e top-5 accuracy; tempo de inferência e número de parâmetros como métricas secundárias.
- **Porquê:** a validação e o teste não são equilibrados (de 111 a 766 fotografias de teste por espécie), e a accuracy seria dominada pelas espécies com mais fotografias. A macro-F1 dá o mesmo peso a cada espécie. A top-5 mede a utilidade real, porque as aplicações mostram uma lista de espécies prováveis.
- **No código:** `notebooks/02_baseline_cnn.ipynb` já calcula a macro-F1, a accuracy e a matriz de confusão, e regista o número de parâmetros. **Falta a top-5 e o tempo de inferência.**
- **Estado:** por fechar.

## Fase 2 · Pipeline e baseline

As quatro decisões estão por fechar no roadmap. Para cada uma, indica-se o que o código faz neste momento.

### D2.1 Divisão treino / validação / teste
- **No código:** split oficial, filtrado às 20 espécies (a opção sugerida). Verificado em `src/data.py`: nenhuma imagem e nenhuma observação (`PN_observation_id`) aparece em dois splits. O teste só se usa uma vez, no fim.
- **Estado:** por fechar.

### D2.2 Data augmentation
- **No código:** flip horizontal, rotação de 0,1 e zoom de 0,2, em camadas Keras, só no treino (a opção sugerida, sem o contraste).
- **Estado:** por fechar.

### D2.3 Baseline
- **No código:** CNN de raiz com 5 camadas convolucionais, como o exemplo de cães e gatos das aulas. O roadmap sugere 2 a 3 blocos.
- **Estado:** por fechar.

### D2.4 Resolução das imagens
- **No código:** 180 × 180 no `02_baseline_cnn`, mas `IMG_SIZE = 224` no `src/config.py`. O roadmap sugere 224 × 224, a entrada nativa dos modelos pré-treinados.
- **Estado:** por fechar. É preciso escolher um valor e usá-lo nos dois sítios.
