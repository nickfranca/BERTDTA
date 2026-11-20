"""
reduce_dimensionality.py

Reducao de dimensionalidade dos embeddings gerados por generate_Embeddings.py,
para analise exploratoria (ver README.md, secao "Proximos passos sugeridos").

Pipeline por entidade (farmacos e proteinas sao processados separadamente --
sao espacos de embedding diferentes, nao comparaveis diretamente):
    1. PCA sobre o embedding bruto (768d ChemBERTa / 1024d ProtBERT).
       Serve como (a) sanity check linear rapido e (b) reducao do custo
       do UMAP/t-SNE, seguindo a recomendacao da documentacao do UMAP e a
       pratica usual em pipelines de single-cell (Kobak & Berens, 2019).
       CORRECAO (02/11/2026): antes este comentario dizia "denoising".
       Era afirmacao sem respaldo -- nada no projeto mediu remocao de ruido.
       O PCA aqui so barateia o UMAP/t-SNE.

ATENCAO (decisao de 02/11/2026): nada deste script entra no caminho do
modelo. As coordenadas 2D geradas aqui servem APENAS para figuras. O modelo
de predicao de afinidade recebe os embeddings COMPLETOS (768d e 1024d), sem
reducao. Por decisao da Nicole, os resultados deste script tambem NAO entram
no texto do TCC; os arquivos ficam no disco. Ver NOTAS.md (02/11).
    2. UMAP sobre os componentes principais -> embedding 2D principal.
    3. t-SNE sobre os componentes principais -> embedding 2D de comparacao
       (McInnes et al., 2018; van der Maaten & Hinton, 2008).

Como rodar:
    pip install scikit-learn umap-learn matplotlib
    python reduce_dimensionality.py

Espera encontrar em ./embeddings/ (gerado por generate_Embeddings.py):
    drug_embeddings.npy, drug_ids.json
    protein_embeddings.npy, protein_ids.json

Gera em ./embeddings/reduced/:
    {entity}_pca.npy          -> componentes principais (n_samples, n_pca_components)
    {entity}_pca_variance.png -> scree plot (variancia explicada acumulada)
    {entity}_umap.npy         -> coordenadas UMAP (n_samples, 2)
    {entity}_umap.png         -> scatter plot UMAP
    {entity}_tsne.npy         -> coordenadas t-SNE (n_samples, 2)
    {entity}_tsne.png         -> scatter plot t-SNE
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP

EMBED_DIR = "embeddings"
OUT_DIR = os.path.join(EMBED_DIR, "reduced")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
PCA_MAX_COMPONENTS = 50

# n_neighbors do UMAP e perplexity do t-SNE dependem do tamanho do dataset:
# datasets pequenos (proteinas, ~229 no KIBA) pedem valores menores para nao
# colapsar a estrutura local em um unico blob.
ENTITY_CONFIG = {
    "drug": {"umap_n_neighbors": 15, "tsne_perplexity": 30},
    "protein": {"umap_n_neighbors": 10, "tsne_perplexity": 20},
}


def load_embeddings(name):
    emb_path = os.path.join(EMBED_DIR, f"{name}_embeddings.npy")
    ids_path = os.path.join(EMBED_DIR, f"{name}_ids.json")
    embeddings = np.load(emb_path)
    with open(ids_path) as f:
        ids = json.load(f)
    return ids, embeddings


def run_pca(embeddings, n_components):
    n_components = min(n_components, embeddings.shape[0], embeddings.shape[1])
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    reduced = pca.fit_transform(embeddings)
    return reduced, pca.explained_variance_ratio_


def plot_scree(explained_variance_ratio, out_path, title):
    cumulative = np.cumsum(explained_variance_ratio)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(cumulative) + 1), cumulative, marker="o", markersize=3)
    ax.set_xlabel("Numero de componentes")
    ax.set_ylabel("Variancia explicada acumulada")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_umap(pca_embeddings, n_neighbors, min_dist=0.1):
    reducer = UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=RANDOM_STATE,
    )
    return reducer.fit_transform(pca_embeddings)


def run_tsne(pca_embeddings, perplexity):
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        random_state=RANDOM_STATE,
    )
    return tsne.fit_transform(pca_embeddings)


def plot_2d(coords, out_path, title):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(coords[:, 0], coords[:, 1], s=8, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def process_entity(name):
    config = ENTITY_CONFIG[name]
    print(f"\n=== {name} ===")

    ids, embeddings = load_embeddings(name)
    print(f"{len(ids)} amostras, embedding original {embeddings.shape[1]}d")

    pca_result, explained_variance_ratio = run_pca(embeddings, PCA_MAX_COMPONENTS)
    np.save(os.path.join(OUT_DIR, f"{name}_pca.npy"), pca_result)
    plot_scree(
        explained_variance_ratio,
        os.path.join(OUT_DIR, f"{name}_pca_variance.png"),
        f"PCA - variancia explicada ({name})",
    )
    total_variance = explained_variance_ratio.sum()
    print(f"PCA: {pca_result.shape[1]} componentes, "
          f"{total_variance:.1%} da variancia total explicada")

    umap_coords = run_umap(pca_result, n_neighbors=config["umap_n_neighbors"])
    np.save(os.path.join(OUT_DIR, f"{name}_umap.npy"), umap_coords)
    plot_2d(umap_coords, os.path.join(OUT_DIR, f"{name}_umap.png"), f"UMAP ({name})")
    print("UMAP: ok")

    tsne_coords = run_tsne(pca_result, perplexity=config["tsne_perplexity"])
    np.save(os.path.join(OUT_DIR, f"{name}_tsne.npy"), tsne_coords)
    plot_2d(tsne_coords, os.path.join(OUT_DIR, f"{name}_tsne.png"), f"t-SNE ({name})")
    print("t-SNE: ok")


def main():
    for name in ENTITY_CONFIG:
        process_entity(name)
    print(f"\nConcluido. Resultados em ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
