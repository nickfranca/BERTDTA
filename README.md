# Pipeline de Embeddings — KIBA (ChemBERTa + ProtBERT)

Missão inicial do TCC: gerar e armazenar embeddings de fármacos (SMILES → ChemBERTa)
e proteínas (sequência de aminoácidos → ProtBERT) do dataset KIBA, para uso
posterior em visualizações e no modelo de predição de DTA.

## Como rodar

Recomendado: **Google Colab** com GPU (Runtime > Change runtime type > GPU).
Rodar localmente é possível, mas ProtBERT é pesado em CPU.

```bash
pip install torch transformers tqdm numpy
python generate_Embeddings.py
```

## O que o script faz

1. Baixa `ligands_can.txt` e `proteins.txt` do repositório oficial do DeepDTA
   (mesma fonte de dados usada no artigo MREDTA).
2. Para cada fármaco (SMILES), gera um embedding com **ChemBERTa**
   (`seyonec/ChemBERTa-zinc-base-v1`).
3. Para cada proteína (sequência de aminoácidos), gera um embedding com
   **ProtBERT** (`Rostlab/prot_bert`).
4. Salva tudo em `./embeddings/`, preservando os IDs originais do KIBA —
   essencial para depois cruzar os embeddings com a matriz de afinidade `Y`.

## Decisões técnicas (documentar no TCC)

- **Pooling**: mean pooling ponderado pela attention mask sobre a última
  hidden layer, em vez do token `[CLS]`. Mean pooling tende a capturar
  melhor a informação distribuída ao longo de toda a sequência — vale
  comparar as duas estratégias como um teste de sensibilidade, se der tempo.
- **Pré-processamento do ProtBERT**: aminoácidos precisam de espaço entre
  si (`"MKT..."` → `"M K T ..."`) e os símbolos raros/ambíguos (U, Z, O, B)
  são mapeados para X, seguindo a convenção do modelo pré-treinado.
- **Truncamento**: `max_len=128` para SMILES **não é folgado**: 22 dos 2111
  SMILES passam disso e foram cortados (o maior tem 502 tokens). Subir para
  512 (máximo do ChemBERTa) resolve. `teste_limite_smiles.py` testa isso: só os
  22 vetores mudam, e pouco; a organização do espaço não muda (ver `NOTAS.md`).
  Sequências de proteína podem passar de 1000 resíduos — `max_length=1000`
  é uma escolha pragmática. Como esse limite inclui os tokens `[CLS]` e
  `[SEP]`, o ProtBERT vê só os primeiros **998 resíduos**: 45 das 229
  proteínas foram truncadas, e em 10 delas o domínio quinase ficou
  inteiro fora do trecho visto (ver `NOTAS.md`, 15/10/2026).

## Saídas

| Arquivo | Conteúdo |
|---|---|
| `drug_embeddings.npy` | matriz (2111, 768) — um vetor por fármaco |
| `protein_embeddings.npy` | matriz (229, 1024) — um vetor por proteína |
| `drug_ids.json` / `protein_ids.json` | mapeamento índice da matriz → ID original do KIBA |
| `drug_smiles.json` / `protein_sequences.json` | textos originais, para inspeção e legendas nos plots |

## Redução de dimensionalidade (`reduce_dimensionality.py`)

Pipeline de análise exploratória sobre os embeddings salvos em `./embeddings/`:
fármacos e proteínas são processados **separadamente** (espaços de embedding
diferentes, não comparáveis diretamente).

Para cada entidade:
1. **PCA** sobre o embedding bruto (768d/1024d) — até 50 componentes.
   Serve como sanity check linear (scree plot da variância explicada) e,
   principalmente, como pré-processamento (denoising + redução de custo)
   antes do UMAP/t-SNE — prática recomendada pela própria documentação do
   UMAP e comum em pipelines de single-cell (Kobak & Berens, 2019).
2. **UMAP** sobre os componentes principais → embedding 2D principal.
3. **t-SNE** sobre os componentes principais → embedding 2D de comparação,
   para checar se a estrutura observada no UMAP é consistente entre métodos
   (van der Maaten & Hinton, 2008; McInnes et al., 2018).

```bash
pip install -r requirements.txt
python reduce_dimensionality.py
```

Saídas em `./embeddings/reduced/`: `{entity}_pca.npy`, `{entity}_pca_variance.png`,
`{entity}_umap.npy`/`.png`, `{entity}_tsne.npy`/`.png`.

`n_neighbors` (UMAP) e `perplexity` (t-SNE) são menores para proteínas
(229 amostras no KIBA) do que para fármacos, para não colapsar a estrutura
local em um único blob — ver `ENTITY_CONFIG` no script.

## Gráficos coloridos por propriedades (`color_embeddings.py`)

Pinta os mapas UMAP/t-SNE já gerados (não recalcula) com propriedades
conhecidas de cada item, para ver se a estrutura do embedding é interpretável:

| Entidade | Propriedade | Fonte |
|---|---|---|
| Fármacos | peso molecular, logP, nº de anéis aromáticos | RDKit, a partir do SMILES |
| Proteínas | tamanho da sequência, truncada (>998 resíduos) | `protein_sequences.json` |
| Proteínas | grupo de quinase (TK, TKL, STE, CK1, AGC, CAMK, CMGC, …) | campo `protein_families` do UniProt (cache em `kiba_raw/protein_families.json`) |

```bash
python color_embeddings.py
```

Saídas: `embeddings/{drug,protein}_properties.csv` e os PNGs em
`embeddings/reduced/colored/`. Grupos de quinase são mostrados como
small multiples (um painel por grupo), porque 9 cores num scatter não são
distinguíveis. Observações e números de cada gráfico estão em `NOTAS.md`.

## Vizinhos próximos (`analise_vizinhos.py`)

Pega pares de itens **próximos no embedding original** (similaridade cosseno),
busca informações sobre eles em bases externas e mede se de fato são
parecidos. As regras de escolha dos pares estão no topo do script.

| Entidade | Fontes | Medidas |
|---|---|---|
| Fármacos | PubChem (propriedades, descrição), ChEMBL (alvos com pChEMBL ≥ 6) | Tanimoto (Morgan r=2), correlação dos perfis de afinidade no KIBA |
| Proteínas | UniProt (família, domínios, função) | identidade de sequência (alinhamento global), correlação dos perfis no KIBA |

```bash
python analise_vizinhos.py
```

Saídas em `resultados/` (`vizinhos_farmacos.json`, `vizinhos_proteinas.json`,
`vizinhos_umap.png`). As consultas ficam em cache em `kiba_raw/`. A matriz de
afinidade `Y` do DeepDTA é um pickle: o script só aceita classes do numpy ao
abri-la e a salva como `kiba_raw/Y.npy`.

## Medição do ambiente (`profile_embeddings.py`)

Roda de novo a geração dos embeddings (mesmas funções de `generate_Embeddings.py`)
medindo tempo por etapa, CPU, RAM, memória de vídeo (se houver GPU) e
armazenamento. No final, compara os vetores novos com os de `embeddings/`
(teste de reprodutibilidade). Os embeddings dessa execução vão para
`embeddings/profiling_run/`.

```bash
python profile_embeddings.py
```

Saídas: `resultados/ambiente_execucao.json`, `resultados/ambiente_timeline.csv`
e `resultados/ambiente_timeline.png`. Números e análise em `NOTAS.md`.

## Próximos passos sugeridos

1. Investigar por que a família de quinase separa pouco no espaço do
   ProtBERT (ver `NOTAS.md`): testar embedding só do domínio quinase ou
   pooling por `[CLS]`. Prioridade: em 10 das 45 proteínas truncadas, o
   domínio quinase ficou inteiro fora dos 998 resíduos vistos (e em 13,
   cortado no meio). Recortar o domínio pelas coordenadas do UniProt, ou
   fazer a média de janelas deslizantes, resolveria isso.
2. Montar o dataset de pares (fármaco, proteína, score Y),
   juntando os embeddings pelos IDs, para treinar o modelo de predição
   (essa é a arquitetura Multi-Trans/DTI Learning do MREDTA — mas você
   pode simplificar para uma cabeça de regressão simples no início e
   complexificar depois).