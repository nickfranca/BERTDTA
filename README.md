# Pipeline de Embeddings — KIBA (ChemBERTa + ProtBERT)

Missão inicial do TCC: gerar e armazenar embeddings de fármacos (SMILES → ChemBERTa)
e proteínas (sequência de aminoácidos → ProtBERT) do dataset KIBA, para uso
posterior em visualizações e no modelo de predição de DTA.

## Como rodar

Recomendado: **Google Colab** com GPU (Runtime > Change runtime type > GPU).
Rodar localmente é possível, mas ProtBERT é pesado em CPU.

```bash
pip install torch transformers tqdm numpy
python generate_kiba_embeddings.py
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
- **Truncamento**: SMILES do KIBA são curtos (max_len=128 é folgado).
  Sequências de proteína podem passar de 1000 resíduos — truncar em 1000
  é uma escolha pragmática; documentar quantas sequências foram afetadas
  (cheque `len(seq) > 1000` antes de rodar, para relatar no TCC).

## Saídas

| Arquivo | Conteúdo |
|---|---|
| `drug_embeddings.npy` | matriz (2111, 768) — um vetor por fármaco |
| `protein_embeddings.npy` | matriz (229, 1024) — um vetor por proteína |
| `drug_ids.json` / `protein_ids.json` | mapeamento índice da matriz → ID original do KIBA |
| `drug_smiles.json` / `protein_sequences.json` | textos originais, para inspeção e legendas nos plots |

## Próximos passos sugeridos

1. **Sanity check**: plot rápido com PCA (2D) dos embeddings de fármacos e
   proteínas separadamente, só para ver se há alguma estrutura visível
   (clusters, outliers) antes de seguir.
2. **Visualização mais rica**: t-SNE ou UMAP sobre os mesmos embeddings,
   colorindo por alguma propriedade conhecida (ex: família de proteína,
   peso molecular do fármaco) — é o material natural para o capítulo de
   "análise exploratória" do TCC.
3. Só depois disso: montar o dataset de pares (fármaco, proteína, score Y),
   juntando os embeddings pelos IDs, para treinar o modelo de predição
   (essa é a arquitetura Multi-Trans/DTI Learning do MREDTA — mas você
   pode simplificar para uma cabeça de regressão simples no início e
   complexificar depois).