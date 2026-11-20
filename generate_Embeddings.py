"""
generate_Embeddings.py

Missao: gerar embeddings de farmacos (ChemBERTa) e proteinas (ProtBERT)
para os datasets do DeepDTA (KIBA e Davis), e salvar em disco para uso
posterior (visualizacao e, depois, treino do modelo de predicao de DTA).

Como rodar:
    - Recomendado: Google Colab com GPU (Runtime > Change runtime type > GPU)
    - pip install torch transformers requests tqdm numpy

    python generate_Embeddings.py                      # KIBA (default)
    python generate_Embeddings.py --dataset davis      # Davis

Datasets (ambos do repositorio oficial do DeepDTA):
    kiba  -> 2111 farmacos x  229 proteinas; rotulo = score KIBA
    davis ->   68 farmacos x  442 proteinas; rotulo = Kd (-log10(Kd/1e9))

Saidas geradas na pasta de saida do dataset (ver DATASETS abaixo):
    - drug_ids.json        -> lista ordenada dos IDs dos farmacos (index -> id)
    - protein_ids.json     -> lista ordenada dos IDs das proteinas (index -> id)
    - drug_embeddings.npy  -> matriz (n_drugs, hidden_dim_chemberta)
    - protein_embeddings.npy -> matriz (n_proteins, hidden_dim_protbert)
    - drug_smiles.json      -> {id: smiles} (guardado para referencia/plots)
    - protein_sequences.json -> {id: sequence} (guardado para referencia)
"""

import argparse
import json
import os
import pickle
import re
import urllib.request

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, BertTokenizer, BertModel


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {DEVICE}")

CHEMBERTA_MODEL = "seyonec/ChemBERTa-zinc-base-v1"
PROTBERT_MODEL = "Rostlab/prot_bert"

# Revisoes FIXAS dos modelos (hash do commit no Hugging Face).
# Sem isso, from_pretrained baixa a versao que estiver no ar no dia, e os
# numeros do TCC poderiam mudar sozinhos. Conferido em 05/11/2026: estas sao
# as revisoes usadas na geracao original (18/08/2026) E as atuais no Hub --
# nenhum dos dois modelos foi alterado desde entao (ChemBERTa: ultima
# modificacao em 20/05/2021; ProtBERT: 16/11/2023). Ver NOTAS.md (05/11).
CHEMBERTA_REVISION = "761d6a18cf99db371e0b43baf3e2d21b3e865a20"
PROTBERT_REVISION = "7a894481acdc12202f0a415dd567f6cfdb698908"

# MAX_LEN_DRUG: numero maximo de TOKENS do SMILES que o ChemBERTa le.
# Alterado de 128 para 512 em 14/11/2026. Os tres motivos, medidos:
#
# 1. CORRIGE DADO INCOMPLETO. Com 128, 22 das 2111 moleculas do KIBA eram
#    truncadas -- todas grandes. No pior caso (SMILES de 590 caracteres, 502
#    tokens) apenas ~25% da molecula era lido, ou seja, o vetor daquela
#    molecula vinha de um quarto da informacao. No Davis nada era cortado
#    (maior SMILES: 92 caracteres).
#
# 2. POR QUE EXATAMENTE 512, e nao outro valor. Dois limites coincidem aqui:
#      - teto da arquitetura: o config do ChemBERTa tem
#        max_position_embeddings = 514 e o RoBERTa reserva 2 posicoes, logo
#        512 e o MAIOR comprimento que o modelo aceita;
#      - suficiencia: o maior SMILES do KIBA tem 502 tokens, logo 512 e
#        suficiente para TODOS. Medido: limite 256 ou 384 ainda cortaria 1
#        molecula; 512 corta 0.
#    Nao ha compromisso a fazer: o maximo possivel e tambem o necessario.
#
# 3. NAO QUEBRA A COMPARACAO COM O DEEPDTA. Eles truncam em 100 CARACTERES
#    (nao tokens), o que corta 57 moleculas -- mais que as nossas 22. Em
#    caracteres de molecula efetivamente lidos: DeepDTA 56,7 de media, nos
#    com 128 tokens 57,6, nos com 512 tokens 58,1 (a molecula completa).
#    A diferenca e de ~2%: nao ha ganho de informacao relevante, so parada
#    de descarte. Diferente do caso do SMILES isomerico, que daria um CAMPO
#    que o arquivo do DeepDTA nao tem (ver NOTAS.md, 10/11).
#
# Custo praticamente nulo: o tokenizador usa padding dinamico (padding=True
# preenche ate a maior sequencia DO LOTE, nao ate max_length), entao subir o
# teto so encarece os lotes que contem as moleculas longas.
MAX_LEN_DRUG = 512
BATCH_SIZE = 16         # reduza se faltar memoria de GPU

DEEPDTA_BASE = "https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data"
FILES = ["ligands_can.txt", "proteins.txt"]

# max_len_protein por dataset: sao os MESMOS valores do DeepDTA
# (1000 no KIBA, 1200 no Davis; Ozturk et al., 2018, arXiv 1801.10193).
# Isso e DELIBERADO: se o truncamento mudasse, mudariam duas coisas de uma vez
# (codificador E pre-processamento) e nao daria para atribuir a diferenca de
# desempenho a troca de CNN por transformer. O corte descarta parte da
# sequencia e e uma limitacao conhecida, registrada em NOTAS.md (02/11).
# Com [CLS] e [SEP], o limite N le N-2 residuos. NAO subir sem ler aquela
# secao: ler mais sequencia tambem dilui o dominio quinase no mean pooling.
#
# Os embeddings do KIBA ficam direto em ./embeddings/ por motivo historico:
# foram gerados antes de o Davis entrar no projeto, e os caminhos aparecem
# nas analises e no diario. Mover tudo para embeddings/kiba/ invalidaria
# essas referencias sem ganho pratico, entao so o Davis usa subpasta.
DATASETS = {
    "kiba": {
        "data_dir": "kiba_raw",
        "out_dir": "embeddings",
        "max_len_protein": 1000,
        # o Y do KIBA ja vem como escore KIBA pre-processado (negado e
        # deslocado pelos autores do DeepDTA): faixa 0,0 a 17,2
        "log_afinidade": False,
    },
    "davis": {
        "data_dir": "davis_raw",
        "out_dir": os.path.join("embeddings", "davis"),
        "max_len_protein": 1200,
        # o Y do Davis vem em Kd BRUTO, em nM (0,016 a 10.000). O DeepDTA
        # converte para pKd antes de treinar -- conferido no codigo deles
        # (source/datahelper.py, linha 147):
        #     Y = -(np.log10(Y/(math.pow(10,9))))
        # Sem isso os alvos ficariam em escala errada e o MSE nao seria
        # comparavel ao publicado. Resulta na faixa 5,0 a 10,8.
        "log_afinidade": True,
    },
}


def download_dataset_files(dataset, data_dir):
    base_url = f"{DEEPDTA_BASE}/{dataset}/"
    for fname in FILES:
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            print(f"Baixando {fname} ...")
            urllib.request.urlretrieve(base_url + fname, path)
        else:
            print(f"{fname} ja existe, pulando download.")


def load_dataset_raw(data_dir):
    with open(os.path.join(data_dir, "ligands_can.txt")) as f:
        ligands = json.load(f)  # {drug_id: smiles}
    with open(os.path.join(data_dir, "proteins.txt")) as f:
        proteins = json.load(f)  # {protein_id: sequence}
    return ligands, proteins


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



def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    parser.add_argument(
        "--dataset", choices=sorted(DATASETS), default="kiba",
        help="qual dataset do DeepDTA usar (default: kiba)",
    )
    parser.add_argument(
        "--only", choices=("drugs", "proteins", "both"), default="both",
        help="gerar so os farmacos, so as proteinas, ou os dois (default: both). "
             "Util para nao refazer as proteinas (~29 min em CPU) quando so o "
             "lado dos farmacos mudou.",
    )
    args = parser.parse_args()

    cfg = DATASETS[args.dataset]
    DATA_DIR = cfg["data_dir"]
    OUT_DIR = cfg["out_dir"]
    max_len_protein = cfg["max_len_protein"]
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Dataset: {args.dataset} | entrada: {DATA_DIR}/ | saida: {OUT_DIR}/ "
          f"| limite de proteina: {max_len_protein} ({max_len_protein - 2} residuos)")

    download_dataset_files(args.dataset, DATA_DIR)
    ligands, proteins = load_dataset_raw(DATA_DIR)
    print(f"Farmacos: {len(ligands)} | Proteinas: {len(proteins)}")

    n_cortadas = sum(1 for s in proteins.values() if len(s) > max_len_protein - 2)
    if n_cortadas:
        print(f"Aviso: {n_cortadas} proteinas passam de {max_len_protein - 2} "
              f"residuos e serao truncadas.")

    # guarda os textos originais para referencia/plots posteriores
    if args.only in ("drugs", "both"):
        with open(os.path.join(OUT_DIR, "drug_smiles.json"), "w") as f:
            json.dump(ligands, f)
    if args.only in ("proteins", "both"):
        with open(os.path.join(OUT_DIR, "protein_sequences.json"), "w") as f:
            json.dump(proteins, f)

    if args.only in ("drugs", "both"):
        # ChemBERTa 
        print("\nCarregando ChemBERTa...")
        drug_tokenizer = AutoTokenizer.from_pretrained(
            CHEMBERTA_MODEL, revision=CHEMBERTA_REVISION
        )
        drug_model = AutoModel.from_pretrained(
            CHEMBERTA_MODEL, revision=CHEMBERTA_REVISION
        ).to(DEVICE).eval()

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

    if args.only in ("proteins", "both"):
        # ProtBERT (proteinas) 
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
        # force_download=True foi REMOVIDO em 05/11/2026: ele rebaixava o cache a
        # cada execucao e abria a porta para baixar uma versao diferente. Testado
        # sem ele e com a revisao fixa: carrega certo (BertTokenizer, vocab 30).
        protein_tokenizer = BertTokenizer.from_pretrained(
            PROTBERT_MODEL, do_lower_case=False, revision=PROTBERT_REVISION
        )
        protein_model = BertModel.from_pretrained(
            PROTBERT_MODEL, revision=PROTBERT_REVISION
        ).to(DEVICE).eval()

        protein_ids, protein_embeddings = generate_embeddings(
            proteins, protein_tokenizer, protein_model, max_len_protein,
            preprocess_fn=preprocess_protein_sequence, desc="Embeddings de proteinas (ProtBERT)"
        )

        np.save(os.path.join(OUT_DIR, "protein_embeddings.npy"), protein_embeddings)
        with open(os.path.join(OUT_DIR, "protein_ids.json"), "w") as f:
            json.dump(protein_ids, f)
        print(f"Embeddings de proteinas salvos: shape {protein_embeddings.shape}")

    print(f"\nConcluido. Arquivos em ./{OUT_DIR}/")


if __name__ == "__main__":
    main()