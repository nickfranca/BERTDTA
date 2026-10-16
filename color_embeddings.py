"""
color_embeddings.py

Colore os scatter plots 2D (UMAP e t-SNE) gerados por reduce_dimensionality.py
com propriedades conhecidas de cada item, para investigar se a estrutura do
espaco de embedding reflete algo interpretavel (ver README.md e NOTAS.md).

Nao recalcula UMAP/t-SNE: reaproveita as coordenadas salvas em
./embeddings/reduced/{entity}_{umap,tsne}.npy (mesma ordem de linhas que
{entity}_ids.json).

Propriedades:
    Farmacos (RDKit, a partir do SMILES):
        - peso molecular (MolWt)
        - logP (Crippen)
        - numero de aneis aromaticos
    Proteinas:
        - tamanho da sequencia (escala log)
        - truncada no embedding (> MAX_RESIDUES_SEEN residuos)
        - grupo de quinase, derivado do campo "protein_families" do UniProt
          (baixado uma vez e guardado em kiba_raw/protein_families.json)

Como rodar:
    pip install -r requirements.txt
    python color_embeddings.py

Gera:
    embeddings/drug_properties.csv, embeddings/protein_properties.csv
    embeddings/reduced/colored/*.png
"""

import csv
import json
import os
import urllib.parse
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.ticker import NullFormatter, ScalarFormatter
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

from reduce_dimensionality import EMBED_DIR, load_embeddings

REDUCED_DIR = os.path.join(EMBED_DIR, "reduced")
OUT_DIR = os.path.join(REDUCED_DIR, "colored")
os.makedirs(OUT_DIR, exist_ok=True)

FAMILIES_CACHE = os.path.join("kiba_raw", "protein_families.json")
UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search?"

MAX_LEN_PROTEIN = 1000  # mesmo valor de generate_Embeddings.py
# max_length conta os tokens especiais [CLS] e [SEP]: o ProtBERT ve 998 residuos
MAX_RESIDUES_SEEN = MAX_LEN_PROTEIN - 2
RANDOM_STATE = 42
METHODS = [("umap", "UMAP"), ("tsne", "t-SNE")]

# Cores (paleta de referencia do skill de dataviz): rampa sequencial de um
# unico matiz (azul) para magnitude; cinza neutro para o "resto" nos destaques.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#b7d3f6", "#6da7ec", "#2a78d6", "#1c5cab", "#0d366b"]
)
HIGHLIGHT = "#2a78d6"
CONTEXT = "#d6d5d0"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"

POINT_SIZE = {"drug": 9, "protein": 22}

# Ordem de exibicao dos grupos de quinase (classificacao de Manning et al., 2002)
KINASE_GROUPS = [
    "TK", "TKL", "STE", "CK1", "AGC", "CAMK", "CMGC",
    "Outras Ser/Thr", "Fora da superfamília PK",
]


# Propriedades

def drug_properties(ids):
    RDLogger.DisableLog("rdApp.*")
    with open(os.path.join(EMBED_DIR, "drug_smiles.json")) as f:
        smiles = json.load(f)

    props = {"mol_weight": [], "logp": [], "aromatic_rings": []}
    n_invalid = 0
    for drug_id in ids:
        mol = Chem.MolFromSmiles(smiles[drug_id])
        if mol is None:
            n_invalid += 1
            for values in props.values():
                values.append(np.nan)
            continue
        props["mol_weight"].append(Descriptors.MolWt(mol))
        props["logp"].append(Crippen.MolLogP(mol))
        props["aromatic_rings"].append(rdMolDescriptors.CalcNumAromaticRings(mol))
    print(f"RDKit: {len(ids) - n_invalid}/{len(ids)} SMILES validos")
    return {k: np.array(v, dtype=float) for k, v in props.items()}, smiles


def fetch_protein_families(ids):
    """Campo 'protein_families' do UniProt para cada acesso, com cache local."""
    if os.path.exists(FAMILIES_CACHE):
        with open(FAMILIES_CACHE) as f:
            families = json.load(f)
        if all(i in families for i in ids):
            return families

    families = {}
    for start in range(0, len(ids), 100):
        chunk = ids[start:start + 100]
        params = {
            "query": " OR ".join(f"accession:{a}" for a in chunk),
            "fields": "accession,protein_families",
            "format": "tsv",
            "size": 500,
        }
        with urllib.request.urlopen(UNIPROT_SEARCH + urllib.parse.urlencode(params), timeout=60) as resp:
            lines = resp.read().decode().splitlines()[1:]
        for line in lines:
            accession, family = (line.split("\t") + [""])[:2]
            families[accession] = family

    with open(FAMILIES_CACHE, "w") as f:
        json.dump(families, f, indent=1)
    return families


def kinase_group(family):
    """Reduz o texto de familia do UniProt a um dos grupos de KINASE_GROUPS."""
    if "Protein kinase superfamily" not in family:
        return "Fora da superfamília PK"
    if "Tyr protein kinase family" in family:
        return "TK"
    for group in ["TKL", "STE", "CK1", "AGC", "CAMK", "CMGC"]:
        if f"{group} Ser/Thr protein kinase family" in family:
            return group
    return "Outras Ser/Thr"


def protein_properties(ids):
    with open(os.path.join(EMBED_DIR, "protein_sequences.json")) as f:
        sequences = json.load(f)
    lengths = np.array([len(sequences[i]) for i in ids])

    try:
        families = fetch_protein_families(ids)
    except OSError as err:
        print(f"Aviso: nao foi possivel baixar familias do UniProt ({err}); "
              "seguindo sem o grupo de quinase.")
        families = {}

    return {
        "seq_length": lengths,
        "truncated": lengths > MAX_RESIDUES_SEEN,
        "family": [families.get(i, "") for i in ids],
        "kinase_group": [kinase_group(families[i]) if i in families else "" for i in ids],
    }


def save_csv(path, ids, columns):
    names = list(columns)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id"] + names)
        for row, item_id in enumerate(ids):
            writer.writerow([item_id] + [columns[n][row] for n in names])


# Graficos

def style_axes(ax, title):
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(CONTEXT)


def load_coords(entity):
    return {m: np.load(os.path.join(REDUCED_DIR, f"{entity}_{m}.npy")) for m, _ in METHODS}


def plot_continuous(entity, coords, values, label, filename, log=False):
    """UMAP e t-SNE lado a lado, coloridos por uma propriedade continua."""
    order = np.random.default_rng(RANDOM_STATE).permutation(len(values))
    values = values.astype(float)
    order = order[~np.isnan(values[order])]
    # escala de cor nos percentis 1-99: poucos outliers (ex.: farmacos de
    # ~3700 Da) comprimiriam todo o resto num unico tom
    vmin, vmax = np.percentile(values[order], [1, 99])
    norm = (LogNorm if log else Normalize)(vmin=vmin, vmax=vmax)
    extend = {(False, False): "neither", (True, False): "min",
              (False, True): "max", (True, True): "both"}[
        (values[order].min() < vmin, values[order].max() > vmax)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, (method, method_label) in zip(axes, METHODS):
        xy = coords[method][order]
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=values[order], cmap=SEQUENTIAL, norm=norm,
                        s=POINT_SIZE[entity], linewidths=0)
        style_axes(ax, method_label)
    cbar = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.02, extend=extend)
    if log:
        ticks = [t for t in (250, 500, 1000, 2000, 4000) if vmin <= t <= vmax]
        cbar.set_ticks(ticks)
        cbar.ax.yaxis.set_major_formatter(ScalarFormatter())
        cbar.ax.yaxis.set_minor_formatter(NullFormatter())
    cbar.set_label(label, color=TEXT_SECONDARY)
    cbar.outline.set_visible(False)
    fig.suptitle(f"{'Fármacos' if entity == 'drug' else 'Proteínas'} — {label}",
                 color=TEXT_PRIMARY, fontsize=13)
    fig.savefig(os.path.join(OUT_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_highlight(ax, xy, mask, size, title):
    ax.scatter(xy[~mask, 0], xy[~mask, 1], c=CONTEXT, s=size, linewidths=0)
    ax.scatter(xy[mask, 0], xy[mask, 1], c=HIGHLIGHT, s=size * 1.3,
               edgecolors="white", linewidths=0.5)
    style_axes(ax, title)


def plot_truncated(coords, truncated, filename):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, (method, method_label) in zip(axes, METHODS):
        plot_highlight(ax, coords[method], truncated, POINT_SIZE["protein"], method_label)
    fig.suptitle(f"Proteínas — truncadas no embedding (> {MAX_RESIDUES_SEEN} resíduos, "
                 f"em azul: {truncated.sum()} de {len(truncated)})",
                 color=TEXT_PRIMARY, fontsize=13)
    fig.savefig(os.path.join(OUT_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_groups(coords, method, method_label, groups, filename):
    """Small multiples: um painel por grupo de quinase, destacado sobre o resto."""
    groups = np.array(groups)
    present = [g for g in KINASE_GROUPS if (groups == g).any()]
    ncols = 3
    nrows = int(np.ceil(len(present) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.8 * nrows))
    for ax, group in zip(axes.flat, present):
        mask = groups == group
        plot_highlight(ax, coords[method], mask, POINT_SIZE["protein"],
                       f"{group} (n={mask.sum()})")
    for ax in list(axes.flat)[len(present):]:
        ax.axis("off")
    fig.suptitle(f"Proteínas por grupo de quinase — {method_label}",
                 color=TEXT_PRIMARY, fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close(fig)


# Main

def process_drugs():
    print("\n=== drug ===")
    ids, _ = load_embeddings("drug")
    props, _ = drug_properties(ids)
    save_csv(os.path.join(EMBED_DIR, "drug_properties.csv"), ids, props)

    coords = load_coords("drug")
    plot_continuous("drug", coords, props["mol_weight"], "Peso molecular (Da)",
                    "drug_mol_weight.png")
    plot_continuous("drug", coords, props["logp"], "logP (Crippen)", "drug_logp.png")
    plot_continuous("drug", coords, props["aromatic_rings"], "Nº de anéis aromáticos",
                    "drug_aromatic_rings.png")


def process_proteins():
    print("\n=== protein ===")
    ids, _ = load_embeddings("protein")
    props = protein_properties(ids)
    save_csv(os.path.join(EMBED_DIR, "protein_properties.csv"), ids, props)
    print(f"{props['truncated'].sum()} de {len(ids)} proteinas truncadas "
          f"(> {MAX_RESIDUES_SEEN} residuos)")

    coords = load_coords("protein")
    plot_continuous("protein", coords, props["seq_length"],
                    "Tamanho da sequência (resíduos, escala log)",
                    "protein_seq_length.png", log=True)
    plot_truncated(coords, props["truncated"], "protein_truncated.png")
    if any(props["kinase_group"]):
        for method, method_label in METHODS:
            plot_groups(coords, method, method_label, props["kinase_group"],
                        f"protein_kinase_group_{method}.png")


def main():
    process_drugs()
    process_proteins()
    print(f"\nConcluido. Graficos em ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
