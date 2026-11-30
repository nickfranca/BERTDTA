"""Exporta dados reais do TCC para o front-end (web/src/data)."""
import csv
import json
import os

import numpy as np

RAIZ = "/home/nicole/unimed/projetos/TCC2"
SAIDA = os.path.join(RAIZ, "web", "src", "data")
os.makedirs(SAIDA, exist_ok=True)


def salvar(nome, obj):
    caminho = os.path.join(SAIDA, nome)
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    print(nome, os.path.getsize(caminho) // 1024, "KB")


# ---------------------------------------------------------------- mapas 2D
def numero(txt):
    try:
        return round(float(txt), 2)
    except (TypeError, ValueError):
        return txt


def mapa(entidade, props_cols):
    xy = np.load(f"{RAIZ}/embeddings/reduced/{entidade}_umap.npy")
    with open(f"{RAIZ}/embeddings/{entidade}_ids.json", encoding="utf-8") as f:
        ids = json.load(f)
    with open(f"{RAIZ}/embeddings/{entidade}_properties.csv", encoding="utf-8") as f:
        props = {linha["id"]: linha for linha in csv.DictReader(f)}
    # normaliza para [-1, 1]
    c = xy.mean(axis=0)
    esc = np.abs(xy - c).max()
    norm = (xy - c) / esc
    pontos = []
    for i, ident in enumerate(ids):
        p = {"id": ident, "x": round(float(norm[i, 0]), 3), "y": round(float(norm[i, 1]), 3)}
        linha = props.get(ident)
        if linha:
            for col, chave in props_cols.items():
                p[chave] = numero(linha[col])
        pontos.append(p)
    return pontos


salvar(
    "mapa_farmacos.json",
    mapa("drug", {"mol_weight": "peso", "logp": "logp", "aromatic_rings": "aneis"}),
)
salvar(
    "mapa_proteinas.json",
    mapa("protein", {"seq_length": "tamanho", "kinase_group": "grupo", "truncated": "truncada"}),
)

# ------------------------------------------------------- predicoes (amostra)
rng = np.random.default_rng(0)
for conj in ("davis", "kiba"):
    d = np.load(f"{RAIZ}/resultados/predicoes_{conj}_cv5.npz")
    yt, yp = d["y_true"], d["y_pred"]
    n = len(yt)
    idx = rng.choice(n, size=min(2500, n), replace=False)
    salvar(
        f"predicoes_{conj}.json",
        {
            "n_total": int(n),
            "amostra": [[round(float(yt[i]), 3), round(float(yp[i]), 3)] for i in idx],
        },
    )

# ------------------------------------------------------------ curvas treino
curvas = {}
for conj in ("davis", "kiba"):
    for suf in ("cv5", "diag"):
        caminho = f"{RAIZ}/resultados/treino_{conj}_{suf}.json"
        if os.path.exists(caminho):
            with open(caminho, encoding="utf-8") as f:
                curvas[f"{conj}_{suf}"] = json.load(f)
salvar("treino.json", curvas)
