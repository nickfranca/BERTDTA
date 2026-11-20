"""
compara_pooling_proteina.py

Fecha a pendencia [10] da secao 3.5: para os FARMACOS mediu-se o efeito de
incluir os tokens especiais na media (mediana de 0,9989 de cosseno, ver
compara_pooling.py). Para as PROTEINAS essa verificacao nunca foi feita, o que
deixava uma assimetria entre as duas secoes do TCC.

Este script faz a medicao equivalente: uma unica passagem do ProtBERT sobre as
proteinas, calculando as duas agregacoes do MESMO forward --

    mean      : media ponderada pela attention_mask, INCLUINDO [CLS] e [SEP]
                (e o que generate_Embeddings.py produz)
    mean_nosp : a mesma media, EXCLUINDO tambem [CLS] e [SEP]

-- e comparando vetor a vetor por cosseno.

Expectativa (a confirmar): o efeito deve ser MENOR que nos farmacos, porque os
dois tokens especiais pesam ~0,35% dos tokens agregados no KIBA, contra 4,3% de
mediana nos SMILES. Se o resultado contrariar isso, e achado relevante.

Checkpoint, revisao e limite vem de generate_Embeddings.py (fonte unica).

Como rodar:
    python compara_pooling_proteina.py                  # KIBA (default)
    python compara_pooling_proteina.py --dataset davis

Custo: ~29 min em CPU para o KIBA (229 proteinas), ~1 h para o Davis (442).
NAO rodar junto com outra geracao: as duas competem pelos mesmos 4 nucleos.

Saida: resultados/compara_pooling_proteina_<dataset>.json
"""

import argparse
import json
import os

import numpy as np
import torch
from tqdm import tqdm
from transformers import BertTokenizer, BertModel

from generate_Embeddings import (
    DATASETS, PROTBERT_MODEL, PROTBERT_REVISION, BATCH_SIZE,
    preprocess_protein_sequence,
)

OUT_DIR = "resultados"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def embed_both(seqs, tokenizer, model, max_len):
    com, sem, n_tokens = [], [], []
    for start in tqdm(range(0, len(seqs), BATCH_SIZE), desc="ProtBERT"):
        batch = [preprocess_protein_sequence(s) for s in seqs[start:start + BATCH_SIZE]]
        enc = tokenizer(
            batch, padding=True, truncation=True,
            max_length=max_len, return_tensors="pt",
        ).to(DEVICE)
        h = model(**enc).last_hidden_state

        mask = enc["attention_mask"].unsqueeze(-1).float()
        com.append(((h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).cpu().numpy())

        especiais = torch.isin(
            enc["input_ids"], torch.tensor(tokenizer.all_special_ids, device=h.device)
        ).unsqueeze(-1).float()
        m2 = mask * (1 - especiais)
        sem.append(((h * m2).sum(1) / m2.sum(1).clamp(min=1e-9)).cpu().numpy())

        n_tokens.extend(mask.sum(1).squeeze(-1).cpu().numpy().tolist())

    return np.concatenate(com), np.concatenate(sem), np.array(n_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="kiba")
    args = ap.parse_args()
    cfg = DATASETS[args.dataset]
    max_len = cfg["max_len_protein"]
    os.makedirs(OUT_DIR, exist_ok=True)

    prot = json.load(open(os.path.join(cfg["data_dir"], "proteins.txt")))
    ids, seqs = list(prot.keys()), list(prot.values())
    print(f"Dataset: {args.dataset} | {len(ids)} proteinas | limite {max_len}")

    tok = BertTokenizer.from_pretrained(
        PROTBERT_MODEL, do_lower_case=False, revision=PROTBERT_REVISION
    )
    model = BertModel.from_pretrained(
        PROTBERT_MODEL, revision=PROTBERT_REVISION
    ).to(DEVICE).eval()

    com, sem, n_tok = embed_both(seqs, tok, model, max_len)

    nn = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
    cos = (nn(com) * nn(sem)).sum(1)
    peso = 2.0 / n_tok * 100   # quanto os 2 especiais representam dos tokens

    # confere que a agregacao "com" reproduz o embedding oficial, quando existe
    oficial_path = os.path.join(cfg["out_dir"], "protein_embeddings.npy")
    desvio = None
    if os.path.exists(oficial_path):
        of = np.load(oficial_path)
        if of.shape == com.shape:
            desvio = float(np.abs(com - of).max())

    saida = {
        "dataset": args.dataset,
        "checkpoint": PROTBERT_MODEL,
        "revisao": PROTBERT_REVISION,
        "max_len_protein": max_len,
        "n_proteinas": len(ids),
        "reproducao_oficial_desvio_max": desvio,
        "cosseno_com_x_sem_especiais": {
            "mediana": round(float(np.median(cos)), 6),
            "media": round(float(np.mean(cos)), 6),
            "minimo": round(float(np.min(cos)), 6),
            "maximo": round(float(np.max(cos)), 6),
            "desvio_padrao": round(float(np.std(cos)), 6),
        },
        "peso_dos_especiais_pct": {
            "mediana": round(float(np.median(peso)), 3),
            "maximo": round(float(np.max(peso)), 3),
        },
        "proteina_mais_afetada": ids[int(np.argmin(cos))],
    }
    path = os.path.join(OUT_DIR, f"compara_pooling_proteina_{args.dataset}.json")
    json.dump(saida, open(path, "w"), indent=2, ensure_ascii=False)

    c = saida["cosseno_com_x_sem_especiais"]
    print("\n" + "=" * 68)
    print(f"cosseno media COM x SEM tokens especiais ({len(ids)} proteinas):")
    print(f"  mediana {c['mediana']} | media {c['media']} | min {c['minimo']} "
          f"| max {c['maximo']} | dp {c['desvio_padrao']}")
    print(f"  proteina mais afetada: {saida['proteina_mais_afetada']}")
    print(f"  peso dos especiais: mediana {saida['peso_dos_especiais_pct']['mediana']}% "
          f"| maximo {saida['peso_dos_especiais_pct']['maximo']}%")
    if desvio is not None:
        print(f"  reproducao do embedding oficial: desvio maximo {desvio:.2e}")
    print(f"\nSalvo em {path}")


if __name__ == "__main__":
    main()
