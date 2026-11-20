"""
compara_variantes_farmaco.py

Compara variantes de representacao do lado dos FARMACOS, com as mesmas tres
medidas de validacao externa de compara_pooling.py (reaproveitadas por import).
So depende dos farmacos -- nada aqui precisa rodar o ProtBERT.

Variantes avaliadas:
    A. zinc-base-v1 + SMILES canonico   (o que o projeto usa hoje: linha de base)
    B. zinc-base-v1 + SMILES isomerico  (decisao: estereoquimica ajuda?)
    C. PubChem10M   + SMILES canonico   (decisao 3: mais dados de pre-treino ajudam?)

Por que estas duas perguntas entram juntas: as duas sao do lado dos farmacos,
usam o mesmo criterio de avaliacao e o mesmo passo de forward. Rodar junto
custa quase o mesmo que rodar uma.

SOBRE A VARIANTE B (estereoquimica)
O arquivo ligands_can.txt nao tem estereoquimica: 2111 farmacos tem apenas
2068 SMILES distintos, ou seja, 32 grupos (75 farmacos) recebem embeddings
IDENTICOS apesar de terem afinidades diferentes no KIBA -- limitacao
registrada em NOTAS.md (15/10). O ligands_iso.txt, da mesma pasta do DeepDTA,
tem os 2111 SMILES distintos. Medido em 05/11: o tokenizador do checkpoint
atual preserva @ e @@ como tokens distintos, entao a informacao chega ao
modelo. Esta variante mede se isso de fato separa os grupos.

SOBRE A VARIANTE C (checkpoint)
PubChem10M_SMILES_BPE_450k tem a MESMA arquitetura do atual (RoBERTa, 6
camadas, 768 dimensoes), mudando so o corpus de pre-treino: ~10 milhoes de
moleculas do PubChem contra ~100 mil do ZINC. Isso isola UMA variavel. O
ChemBERTa-2 (77M) foi deixado de fora de proposito: tem 3 camadas e 384
dimensoes, ou seja, mudaria tres coisas ao mesmo tempo.

CUIDADO METODOLOGICO (a regua tem de ser a mesma)
As fingerprints de Morgan usadas como verdade externa sao SEMPRE calculadas a
partir do SMILES CANONICO, nas tres variantes. Se a variante B usasse
fingerprints isomericas, cada variante seria medida com uma regua diferente e
a comparacao perderia sentido. Para a pergunta especifica da estereoquimica
existe uma checagem propria, direta: o cosseno dentro dos 32 grupos que eram
duplicados.

Como rodar:
    python compara_variantes_farmaco.py

Entradas: embeddings/drug_ids.json, embeddings/drug_smiles.json,
          kiba_raw/ligands_iso.txt, kiba_raw/Y.npy
Saidas:   embeddings/drug_embeddings_iso.npy
          embeddings/drug_embeddings_pubchem10m.npy
          resultados/compara_variantes_farmaco.json
"""

import json
import os
from collections import defaultdict

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

from compara_pooling import cosine_matrix, evaluate, MAX_LEN_DRUG, BATCH_SIZE, SEED

RDLogger.DisableLog("rdApp.*")

EMBED_DIR = "embeddings"
RAW_DIR = "kiba_raw"
OUT_DIR = "resultados"

ZINC = ("seyonec/ChemBERTa-zinc-base-v1", "761d6a18cf99db371e0b43baf3e2d21b3e865a20")
PUBCHEM10M = ("seyonec/PubChem10M_SMILES_BPE_450k", "c18fccd09b3326bf2d4633412c256d7db872156d")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def embed_mean(smiles_list, model_name, revision, desc):
    """Mean pooling ponderado pela attention_mask -- igual a generate_Embeddings.py."""
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModel.from_pretrained(model_name, revision=revision).to(DEVICE).eval()

    out = []
    for start in tqdm(range(0, len(smiles_list), BATCH_SIZE), desc=desc):
        enc = tok(
            smiles_list[start:start + BATCH_SIZE], padding=True, truncation=True,
            max_length=MAX_LEN_DRUG, return_tensors="pt",
        ).to(DEVICE)
        h = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).cpu().numpy())

    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out)


def checa_estereoisomeros(emb, ids, smiles_can):
    """
    Checagem direta da pergunta da estereoquimica: nos grupos que tinham SMILES
    canonico identico, os embeddings passaram a diferir?
    Retorna o cosseno medio e o minimo DENTRO dos grupos (1,0 = ainda identicos).
    """
    grupos = defaultdict(list)
    for i, d in enumerate(ids):
        grupos[smiles_can[d]].append(i)
    grupos = [g for g in grupos.values() if len(g) > 1]

    normed = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    cos_intra = []
    for g in grupos:
        sub = normed[g] @ normed[g].T
        cos_intra.extend(sub[np.triu_indices(len(g), 1)].tolist())

    return {
        "n_grupos": len(grupos),
        "n_farmacos": sum(len(g) for g in grupos),
        "n_pares": len(cos_intra),
        "cosseno_intragrupo_medio": round(float(np.mean(cos_intra)), 6),
        "cosseno_intragrupo_minimo": round(float(np.min(cos_intra)), 6),
        "pares_ainda_identicos": int(sum(c > 0.99999 for c in cos_intra)),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    ids = json.load(open(os.path.join(EMBED_DIR, "drug_ids.json")))
    can_map = json.load(open(os.path.join(EMBED_DIR, "drug_smiles.json")))
    iso_map = json.load(open(os.path.join(RAW_DIR, "ligands_iso.txt")))
    Y = np.load(os.path.join(RAW_DIR, "Y.npy"))

    can = [can_map[i] for i in ids]
    iso = [iso_map[i] for i in ids]
    print(f"Farmacos: {len(ids)} | canonicos distintos: {len(set(can))} | "
          f"isomericos distintos: {len(set(iso))}")

    # regua fixa para as tres variantes: fingerprints do SMILES CANONICO
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in can]
    profiles = [Y[i] for i in range(len(ids))]

    # O limite entra no NOME do arquivo. Em 05/11 as variantes foram geradas
    # com MAX_LEN_DRUG = 128; em 14/11 o projeto passou para 512 e os arquivos
    # antigos continuaram no disco, de modo que o reaproveitamento abaixo os
    # usaria como se fossem atuais -- comparando colunas de configuracoes
    # diferentes. Com o limite no nome, uma mudanca de config gera outro nome e
    # a colisao deixa de ser possivel. Os arquivos de 128 foram preservados
    # com o sufixo _len128.
    L = MAX_LEN_DRUG
    variantes = [
        ("A. zinc-base-v1 + canonico (atual)", ZINC, can, "drug_embeddings.npy"),
        ("B. zinc-base-v1 + isomerico", ZINC, iso, f"drug_embeddings_iso_len{L}.npy"),
        ("C. PubChem10M + canonico", PUBCHEM10M, can, f"drug_embeddings_pubchem10m_len{L}.npy"),
        ("D. PubChem10M + isomerico", PUBCHEM10M, iso, f"drug_embeddings_pubchem10m_iso_len{L}.npy"),
    ]

    resultados = []
    for label, (name, rev), smiles, fname in variantes:
        print(f"\n--- {label}")
        path = os.path.join(EMBED_DIR, fname)
        # reaproveita o que ja esta no disco. Se mudar checkpoint, revisao ou
        # MAX_LEN_DRUG, apagar os .npy das variantes antes de rodar de novo.
        if os.path.exists(path):
            emb = np.load(path)
            print(f"    reaproveitado de {path}")
        else:
            emb = embed_mean(smiles, name, rev, label[:2])
            np.save(path, emb)

        rng = np.random.default_rng(SEED)   # mesmos pares aleatorios nas tres
        r = evaluate(emb, fps, profiles, rng, label)
        r["checkpoint"] = name
        r["revisao"] = rev
        r["smiles"] = "isomerico" if smiles is iso else "canonico"
        r["estereoisomeros"] = checa_estereoisomeros(emb, ids, can_map)
        resultados.append(r)

    saida = {
        "n_farmacos": len(ids),
        "max_len_drug": MAX_LEN_DRUG,
        "regua_externa": "fingerprints de Morgan sempre do SMILES canonico",
        "criterio": "maior = melhor nas tres medidas",
        "resultados": resultados,
    }
    path = os.path.join(OUT_DIR, "compara_variantes_farmaco.json")
    json.dump(saida, open(path, "w"), indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print(f"{'variante':36} {'Tani':>6} {'Spear':>6} {'KIBA':>6} {'cos.med':>8}")
    for r in resultados:
        print(f"{r['estrategia'][:36]:36} "
              f"{r['tanimoto_vizinho_medio']:>6.3f} "
              f"{r['spearman_cosseno_x_tanimoto']:>6.3f} "
              f"{r['perfil_kiba_vizinho_mediana']:>6.3f} "
              f"{r['cosseno_medio_todos_os_pares']:>8.3f}")
    print(f"\n{'variante':36} {'grupos':>7} {'cos.intra':>10} {'ainda iguais':>13}")
    for r in resultados:
        e = r["estereoisomeros"]
        print(f"{r['estrategia'][:36]:36} {e['n_grupos']:>7} "
              f"{e['cosseno_intragrupo_medio']:>10.4f} "
              f"{e['pares_ainda_identicos']:>7}/{e['n_pares']}")
    print(f"\nSalvo em {path}")


if __name__ == "__main__":
    main()
