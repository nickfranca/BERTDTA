"""
teste_limite_smiles.py

Teste: o grupo isolado de moleculas grandes no UMAP dos farmacos existe por
causa do TRUNCAMENTO dos SMILES ou porque as moleculas sao GRANDES?

Contexto (NOTAS.md, 15/10, Fundamentos F9): com MAX_LEN_DRUG = 128 (126 tokens
uteis), 22 dos 2111 SMILES foram cortados. Os 22 estao fora da nuvem principal
do UMAP, 21 deles num mesmo grupo de 66 farmacos grandes. Como so moleculas
grandes sao cortadas, corte e tamanho andam juntos.

O que este script faz:
    1. Gera de novo os embeddings dos farmacos com max_length = 512 (o maximo
       do ChemBERTa; o maior SMILES do KIBA tem 502 tokens, entao nada e cortado).
       Salva em embeddings/teste_smiles_512/ -- NAO substitui os originais.
    2. Compara vetor a vetor com os originais (truncados x nao truncados).
    3. No espaco original (768d): vizinhos dos 22 antes x depois.
    4. Refaz PCA + UMAP com o MESMO procedimento de reduce_dimensionality.py e
       verifica se os 22 continuam fora da nuvem principal (DBSCAN).
    5. Controle sem gerar nada: onde ficam as moleculas GRANDES que NAO foram
       cortadas? Se tambem ficam no grupo isolado, o tamanho ja explica.

Como rodar:
    python teste_limite_smiles.py

Saidas:
    embeddings/teste_smiles_512/drug_embeddings.npy (+ drug_umap_limite128/512.npy)
    resultados/teste_limite_smiles.json
    resultados/teste_limite_smiles.png
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from transformers import AutoModel, AutoTokenizer

import generate_Embeddings as ge
from reduce_dimensionality import ENTITY_CONFIG, PCA_MAX_COMPONENTS, load_embeddings, run_pca, run_umap

NEW_MAX_LEN = 512
OUT_DIR = os.path.join("embeddings", "teste_smiles_512")
RESULTS_DIR = "resultados"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

DBSCAN_EPS = 0.5      # mesmo valor usado na verificacao de 15/10
DBSCAN_MIN_SAMPLES = 5
LARGE_MW = 900        # "molecula grande" para o controle; o menor truncado tem 921 Da
K_NEIGHBORS = 10


def cosine_rows(a, b):
    return np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def neighbors(emb, k):
    x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    return np.argsort(-sim, axis=1)[:, :k]


def outside_main_cloud(coords):
    """True para quem esta fora da maior nuvem do mapa 2D (DBSCAN)."""
    labels = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(coords)
    main = np.bincount(labels[labels >= 0]).argmax()
    return labels != main, labels


def main():
    ids, old_emb = load_embeddings("drug")
    with open(os.path.join("embeddings", "drug_smiles.json")) as f:
        smiles = json.load(f)
    with open(os.path.join("embeddings", "drug_properties.csv")) as f:
        props = {row["id"]: row for row in csv.DictReader(f)}
    mw = np.array([float(props[i]["mol_weight"]) for i in ids])

    tokenizer = AutoTokenizer.from_pretrained(ge.CHEMBERTA_MODEL)
    n_tokens = np.array([len(tokenizer(smiles[i])["input_ids"]) for i in ids])
    truncated = n_tokens > ge.MAX_LEN_DRUG
    print(f"{truncated.sum()} SMILES passavam de {ge.MAX_LEN_DRUG} tokens; "
          f"maior: {n_tokens.max()} (novo limite: {NEW_MAX_LEN})")

    # 1. gerar de novo, mesmo codigo, so muda o max_length
    new_path = os.path.join(OUT_DIR, "drug_embeddings.npy")
    if os.path.exists(new_path):
        new_emb = np.load(new_path)
    else:
        model = AutoModel.from_pretrained(ge.CHEMBERTA_MODEL).to(ge.DEVICE).eval()
        new_ids, new_emb = ge.generate_embeddings(
            smiles, tokenizer, model, NEW_MAX_LEN, desc=f"ChemBERTa max_len={NEW_MAX_LEN}")
        assert new_ids == ids, "ordem dos IDs mudou"
        np.save(new_path, new_emb)

    # 2. comparacao vetor a vetor
    cos = cosine_rows(old_emb, new_emb)
    diff = np.abs(old_emb - new_emb).max(axis=1)

    # 3. vizinhos no espaco original, antes x depois
    nn_old = neighbors(old_emb, K_NEIGHBORS)
    nn_new = neighbors(new_emb, K_NEIGHBORS)
    t_idx = np.where(truncated)[0]
    overlap = [len(set(nn_old[i]) & set(nn_new[i])) / K_NEIGHBORS for i in t_idx]
    nb_trunc_old = [truncated[nn_old[i]].mean() for i in t_idx]
    nb_trunc_new = [truncated[nn_new[i]].mean() for i in t_idx]
    nb_mw_old = [np.median(mw[nn_old[i]]) for i in t_idx]
    nb_mw_new = [np.median(mw[nn_new[i]]) for i in t_idx]

    # 4. mapas recalculados AGORA para os dois conjuntos, com o mesmo codigo e a
    # mesma versao do umap-learn. Comparar com o mapa de agosto misturaria o
    # efeito do limite com uma possivel diferenca de versao da biblioteca.
    def umap_of(emb, path):
        if os.path.exists(path):
            return np.load(path)
        pca, _ = run_pca(emb, PCA_MAX_COMPONENTS)
        coords = run_umap(pca, n_neighbors=ENTITY_CONFIG["drug"]["umap_n_neighbors"])
        np.save(path, coords)
        return coords

    august_coords = np.load(os.path.join("embeddings", "reduced", "drug_umap.npy"))
    old_coords = umap_of(old_emb, os.path.join(OUT_DIR, "drug_umap_limite128.npy"))
    new_coords = umap_of(new_emb, os.path.join(OUT_DIR, "drug_umap_limite512.npy"))
    umap_reproduces_august = bool(np.allclose(old_coords, august_coords, atol=1e-4))
    out_old, labels_old = outside_main_cloud(old_coords)
    out_new, labels_new = outside_main_cloud(new_coords)

    # 5. controle: moleculas grandes que NAO foram cortadas
    large_ok = (mw > LARGE_MW) & ~truncated
    big_group = np.bincount(labels_old[truncated & (labels_old >= 0)]).argmax()
    in_big_old = labels_old == big_group

    report = {
        "limite_antigo_tokens": ge.MAX_LEN_DRUG,
        "limite_novo_tokens": NEW_MAX_LEN,
        "n_truncados": int(truncated.sum()),
        "vetores": {
            "nao_truncados_diferenca_absoluta_max": float(diff[~truncated].max()),
            "nao_truncados_cosseno_min": round(float(cos[~truncated].min()), 6),
            "truncados_cosseno_antes_depois": {
                "min": round(float(cos[truncated].min()), 4),
                "mediana": round(float(np.median(cos[truncated])), 4),
                "max": round(float(cos[truncated].max()), 4)},
        },
        "vizinhos_dos_truncados_k10": {
            "fracao_vizinhos_mantidos_mediana": round(float(np.median(overlap)), 2),
            "fracao_de_vizinhos_que_tambem_sao_truncados_antes": round(float(np.mean(nb_trunc_old)), 2),
            "fracao_de_vizinhos_que_tambem_sao_truncados_depois": round(float(np.mean(nb_trunc_new)), 2),
            "peso_molecular_mediano_dos_vizinhos_antes": round(float(np.median(nb_mw_old))),
            "peso_molecular_mediano_dos_vizinhos_depois": round(float(np.median(nb_mw_new))),
            "peso_molecular_mediano_dos_proprios_truncados": round(float(np.median(mw[truncated]))),
            "peso_molecular_mediano_geral": round(float(np.median(mw))),
        },
        "mapa_umap": {
            "umap_recalculado_igual_ao_de_agosto": umap_reproduces_august,
            "truncados_fora_da_nuvem_principal_antes": int((truncated & out_old).sum()),
            "truncados_fora_da_nuvem_principal_depois": int((truncated & out_new).sum()),
            "fracao_de_todos_fora_da_nuvem_antes": round(float(out_old.mean()), 3),
            "fracao_de_todos_fora_da_nuvem_depois": round(float(out_new.mean()), 3),
        },
        "controle_moleculas_grandes_nao_truncadas": {
            "criterio": f"peso molecular > {LARGE_MW} Da e SMILES <= {ge.MAX_LEN_DRUG} tokens",
            "n": int(large_ok.sum()),
            "no_grupo_isolado_dos_truncados_mapa_antigo": int((large_ok & in_big_old).sum()),
            "fora_da_nuvem_principal_mapa_antigo": int((large_ok & out_old).sum()),
            "tamanho_do_grupo_isolado": int(in_big_old.sum()),
            "peso_molecular_mediano_dos_nao_truncados_do_grupo": round(float(np.median(mw[in_big_old & ~truncated]))),
        },
        "por_farmaco_truncado": [
            {"id": ids[i], "tokens": int(n_tokens[i]), "peso_molecular": round(float(mw[i])),
             "fracao_lida_antes": round((ge.MAX_LEN_DRUG - 2) / (n_tokens[i] - 2), 2),
             "cosseno_antes_depois": round(float(cos[i]), 4),
             "vizinhos_mantidos_k10": overlap[k],
             "fora_da_nuvem_antes": bool(out_old[i]), "fora_da_nuvem_depois": bool(out_new[i])}
            for k, i in enumerate(t_idx)],
    }
    with open(os.path.join(RESULTS_DIR, "teste_limite_smiles.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    plot(old_coords, new_coords, truncated, large_ok,
         os.path.join(RESULTS_DIR, "teste_limite_smiles.png"))
    print(json.dumps({k: v for k, v in report.items() if k != "por_farmaco_truncado"},
                     indent=2, ensure_ascii=False))


def plot(old_coords, new_coords, truncated, large_ok, out_path):
    """Mapas antes x depois; truncados e grandes nao truncados destacados (2 cores)."""
    base, c_trunc, c_large = "#d4d3cd", "#eb6834", "#2a78d6"
    ink, muted = "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6))
    panels = [(old_coords, f"Antes: limite de {ge.MAX_LEN_DRUG} tokens (22 SMILES cortados)"),
              (new_coords, f"Depois: limite de {NEW_MAX_LEN} tokens (nenhum cortado)")]
    for ax, (coords, title) in zip(axes, panels):
        rest = ~truncated & ~large_ok
        ax.scatter(*coords[rest].T, s=6, color=base, lw=0, zorder=1)
        ax.scatter(*coords[truncated].T, s=30, color=c_trunc, edgecolor="white", lw=1,
                   zorder=2, label=f"SMILES cortados no limite antigo ({truncated.sum()})")
        ax.scatter(*coords[large_ok].T, s=30, color=c_large, edgecolor="white", lw=1,
                   zorder=3, label=f"grandes (> {LARGE_MW} Da) não cortados ({large_ok.sum()})")
        # muitos pontos ficam empilhados: rotulo com a contagem de cada amontoado
        highlighted = np.where(truncated | large_ok)[0]
        groups = DBSCAN(eps=DBSCAN_EPS, min_samples=1).fit_predict(coords[highlighted])
        for g in set(groups):
            members = highlighted[groups == g]
            n_t, n_l = int(truncated[members].sum()), int(large_ok[members].sum())
            parts = ([f"{n_t} cortado{'s' if n_t > 1 else ''}"] if n_t else []) + \
                    ([f"{n_l} grande{'s' if n_l > 1 else ''} não cortado{'s' if n_l > 1 else ''}"] if n_l else [])
            x, y = coords[members].mean(axis=0)
            ax.annotate(" + ".join(parts), xy=(x, y), xytext=(10, -14), textcoords="offset points",
                        fontsize=8, color=ink, zorder=4,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        ax.set_title(title, color=ink, fontsize=10.5, loc="left")
        ax.set_xticks([]), ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.02), ncol=2,
                   frameon=False, fontsize=9, labelcolor=muted)
    fig.suptitle("UMAP dos fármacos antes e depois de aumentar o limite de tokens do SMILES "
                 "(os dois mapas são recalculados: a posição absoluta não é comparável, "
                 "só a vizinhança)", color=ink, fontsize=10.5, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
