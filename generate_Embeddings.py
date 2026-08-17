"""
generate_kiba_embeddings.py

Missao: gerar embeddings de farmacos (ChemBERTa) e proteinas (ProtBERT)
para o dataset KIBA, e salvar em disco para uso posterior (visualizacao
e, depois, treino do modelo de predicao de DTA).

Como rodar:
    - Recomendado: Google Colab com GPU (Runtime > Change runtime type > GPU)
    - pip install torch transformers requests tqdm numpy

Saidas geradas na pasta ./embeddings/:
    - drug_ids.json        -> lista ordenada dos IDs dos farmacos (index -> id)
    - protein_ids.json     -> lista ordenada dos IDs das proteinas (index -> id)
    - drug_embeddings.npy  -> matriz (n_drugs, hidden_dim_chemberta)
    - protein_embeddings.npy -> matriz (n_proteins, hidden_dim_protbert)
    - drug_smiles.json      -> {id: smiles} (guardado para referencia/plots)
    - protein_sequences.json -> {id: sequence} (guardado para referencia)
"""

import json
import os
import pickle
import re
import urllib.request

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, BertTokenizer, BertModel

# ------------------------------------------------------------------
# 0. Configuracoes gerais
# ------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {DEVICE}")

DATA_DIR = "kiba_raw"
OUT_DIR = "embeddings"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

CHEMBERTA_MODEL = "seyonec/ChemBERTa-zinc-base-v1"
PROTBERT_MODEL = "Rostlab/prot_bert"

MAX_LEN_DRUG = 128      # SMILES do KIBA sao curtos, 128 tokens sobra folga
MAX_LEN_PROTEIN = 1000  # sequencias de proteina podem ser longas -> truncar
BATCH_SIZE = 16         # reduza se faltar memoria de GPU

# ------------------------------------------------------------------
# 1. Baixar dados brutos do KIBA (repositorio original DeepDTA)
# ------------------------------------------------------------------
BASE_URL = "https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/kiba/"
FILES = ["ligands_can.txt", "proteins.txt"]


def download_kiba_files():
    for fname in FILES:
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            print(f"Baixando {fname} ...")
            urllib.request.urlretrieve(BASE_URL + fname, path)
        else:
            print(f"{fname} ja existe, pulando download.")


def load_kiba_raw():
    with open(os.path.join(DATA_DIR, "ligands_can.txt")) as f:
        ligands = json.load(f)  # {drug_id: smiles}
    with open(os.path.join(DATA_DIR, "proteins.txt")) as f:
        proteins = json.load(f)  # {protein_id: sequence}
    return ligands, proteins


# ------------------------------------------------------------------
# 2. Pre-processamento especifico de cada modelo
# ------------------------------------------------------------------
def preprocess_protein_sequence(seq: str) -> str:
    """
    ProtBERT foi treinado esperando:
      - um espaco entre cada aminoacido
      - aminoacidos raros/ambiguos (U, Z, O, B) mapeados para X
    Sem isso o tokenizer trata a sequencia como texto comum e o
    resultado nao tem relacao com o que o modelo aprendeu.
    """
    seq = re.sub(r"[UZOB]", "X", seq)
    return " ".join(list(seq))


# ------------------------------------------------------------------
# 3. Extracao de embeddings (mean pooling sobre a ultima hidden layer)
# ------------------------------------------------------------------
@torch.no_grad()
def embed_batch(texts, tokenizer, model, max_len):
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    ).to(DEVICE)

    outputs = model(**encoded)
    last_hidden = outputs.last_hidden_state  # (batch, seq_len, hidden_dim)

    # mean pooling ponderado pela attention_mask (ignora tokens de padding)
    mask = encoded["attention_mask"].unsqueeze(-1).float()
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    mean_pooled = summed / counts

    return mean_pooled.cpu().numpy()


def generate_embeddings(id_to_text, tokenizer, model, max_len, preprocess_fn=None, desc=""):
    ids = list(id_to_text.keys())
    texts = [id_to_text[i] for i in ids]
    if preprocess_fn:
        texts = [preprocess_fn(t) for t in texts]

    all_embeddings = []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc=desc):
        batch = texts[start:start + BATCH_SIZE]
        emb = embed_batch(batch, tokenizer, model, max_len)
        all_embeddings.append(emb)

    embeddings = np.concatenate(all_embeddings, axis=0)
    return ids, embeddings


# ------------------------------------------------------------------
# 4. Pipeline principal
# ------------------------------------------------------------------
def main():
    download_kiba_files()
    ligands, proteins = load_kiba_raw()
    print(f"Farmacos: {len(ligands)} | Proteinas: {len(proteins)}")

    # guarda os textos originais para referencia/plots posteriores
    with open(os.path.join(OUT_DIR, "drug_smiles.json"), "w") as f:
        json.dump(ligands, f)
    with open(os.path.join(OUT_DIR, "protein_sequences.json"), "w") as f:
        json.dump(proteins, f)

    # --------------------- ChemBERTa (farmacos) ---------------------
    print("\nCarregando ChemBERTa...")
    drug_tokenizer = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL)
    drug_model = AutoModel.from_pretrained(CHEMBERTA_MODEL).to(DEVICE).eval()

    drug_ids, drug_embeddings = generate_embeddings(
        ligands, drug_tokenizer, drug_model, MAX_LEN_DRUG,
        preprocess_fn=None, desc="Embeddings de farmacos (ChemBERTa)"
    )

    np.save(os.path.join(OUT_DIR, "drug_embeddings.npy"), drug_embeddings)
    with open(os.path.join(OUT_DIR, "drug_ids.json"), "w") as f:
        json.dump(drug_ids, f)
    print(f"Embeddings de farmacos salvos: shape {drug_embeddings.shape}")

    # libera memoria de GPU antes de carregar o proximo modelo
    del drug_model
    torch.cuda.empty_cache()

    # --------------------- ProtBERT (proteinas) ---------------------
    print("\nCarregando ProtBERT...")
    # BertTokenizer (em vez de AutoTokenizer) evita a logica de
    # auto-deteccao/conversao que depende do sentencepiece e que tem
    # se mostrado instavel em algumas versoes do transformers no Colab.
    # ProtBERT usa vocabulario WordPiece (vocab.txt), compativel nativamente
    # com BertTokenizer, sem qualquer conversao necessaria.
    # BertModel (em vez de AutoModel) e necessario aqui porque o config.json
    # do Rostlab/prot_bert e de um formato antigo, sem o campo "model_type"
    # que o AutoModel usa para decidir qual arquitetura instanciar. Como
    # ja sabemos que a arquitetura e BERT, carregamos explicitamente.
    protein_tokenizer = BertTokenizer.from_pretrained(
        PROTBERT_MODEL, do_lower_case=False, force_download=True
    )
    protein_model = BertModel.from_pretrained(
        PROTBERT_MODEL, force_download=True
    ).to(DEVICE).eval()

    protein_ids, protein_embeddings = generate_embeddings(
        proteins, protein_tokenizer, protein_model, MAX_LEN_PROTEIN,
        preprocess_fn=preprocess_protein_sequence, desc="Embeddings de proteinas (ProtBERT)"
    )

    np.save(os.path.join(OUT_DIR, "protein_embeddings.npy"), protein_embeddings)
    with open(os.path.join(OUT_DIR, "protein_ids.json"), "w") as f:
        json.dump(protein_ids, f)
    print(f"Embeddings de proteinas salvos: shape {protein_embeddings.shape}")

    print("\nConcluido. Arquivos em ./embeddings/")


if __name__ == "__main__":
    main()