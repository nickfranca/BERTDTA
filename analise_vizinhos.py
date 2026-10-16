"""
analise_vizinhos.py

Extra 2 do orientador: pegar itens PROXIMOS no espaco do embedding, buscar
informacoes sobre eles em bases externas e verificar se de fato tem
caracteristicas semelhantes. Feito para farmacos e para proteinas.

"Proximo" = similaridade cosseno no embedding ORIGINAL (768d ChemBERTa /
1024d ProtBERT), nao no mapa 2D do UMAP/t-SNE, que distorce distancias.

Regras de escolha dos pares (fixas no codigo, para nao virar escolha a dedo):
    Farmacos
      1. par mais proximo de todo o dataset com SMILES diferentes
         (SMILES identicos geram embeddings identicos, ver NOTAS.md)
      2. pares de vizinhos mais proximos MUTUOS (A e o 1o vizinho de B e
         B e o 1o vizinho de A, considerando os 2111 farmacos) em que os dois
         tem nome no ChEMBL -- farmacos com nome tem literatura para comparar.
         Lista todos; o aprofundamento e feito em DRUG_DEEP_DIVE.
      3. contraste: o par MENOS similar entre os farmacos com nome
    Proteinas
      1. os 3 pares mais proximos de todo o dataset
      2. o par mais proximo cujos grupos de quinase sao DIFERENTES
         (contraexemplo: proximo no embedding, mas de familias distintas)
      3. contraste: o par menos similar

Para cada par, alem das informacoes textuais (PubChem/ChEMBL/UniProt):
    - farmacos: similaridade de Tanimoto (Morgan r=2, 2048 bits) e
      propriedades do PubChem (formula, peso, XLogP, TPSA, doadores/aceptores)
    - proteinas: identidade de sequencia (alinhamento global, BLOSUM62)
    - ambos: correlacao de Pearson entre os perfis de afinidade no proprio
      KIBA (linhas/colunas da matriz Y), so nas posicoes medidas para os dois

Como rodar:
    pip install rdkit biopython scipy
    python analise_vizinhos.py

Entradas: embeddings/*.npy e *_ids.json, embeddings/*_smiles|sequences.json,
          embeddings/protein_properties.csv (gerado por color_embeddings.py)
Cache das consultas (para nao repetir chamadas a rede):
          kiba_raw/chembl_names.json, kiba_raw/Y.npy, kiba_raw/vizinhos_cache/
Saidas:   resultados/vizinhos_farmacos.json, resultados/vizinhos_proteinas.json,
          resultados/vizinhos_umap.png
"""

import csv
import json
import os
import pickle
import time
import urllib.parse
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import pearsonr

from reduce_dimensionality import load_embeddings

RDLogger.DisableLog("rdApp.*")

EMBED_DIR = "embeddings"
RAW_DIR = "kiba_raw"
CACHE_DIR = os.path.join(RAW_DIR, "vizinhos_cache")
RESULTS_DIR = "resultados"
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

Y_URL = "https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/kiba/Y"
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
PUBCHEM_API = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
UNIPROT_API = "https://rest.uniprot.org/uniprotkb"

# Pares de farmacos aprofundados (todos saem da regra 2): sao vizinhos mutuos
# e tambem os mais bem documentados na literatura entre os pares listados.
DRUG_DEEP_DIVE = [("CHEMBL23327", "CHEMBL23254"),     # Purvalanol A / B
                  ("CHEMBL296586", "CHEMBL336961")]   # Kenpaullone / Azakenpaullone

MIN_COMMON_MEASURES = 10  # minimo de medidas em comum para correlacionar perfis


# ---------------------------------------------------------------- utilidades

def fetch_json(url, cache_name):
    """GET com cache em disco. Consultas so a bases publicas, com IDs do KIBA."""
    path = os.path.join(CACHE_DIR, cache_name + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = json.load(resp)
    except Exception as e:  # registra a falha em vez de derrubar a analise
        data = {"erro": str(e), "url": url}
    with open(path, "w") as f:
        json.dump(data, f)
    time.sleep(0.3)  # PubChem pede no maximo 5 requisicoes por segundo
    return data


def cosine_matrix(emb):
    x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    return sim


def neighbor_rank(sim, i, j):
    """Posicao de j na lista de vizinhos de i (1 = vizinho mais proximo)."""
    return int((sim[i] > sim[i, j]).sum()) + 1


def load_affinity_matrix():
    """
    Matriz Y do KIBA (2111 farmacos x 229 proteinas, NaN = nao medido), na mesma
    ordem de ligands_can.txt / proteins.txt -- a mesma ordem dos embeddings.
    No DeepDTA ela e um pickle. Pickle de fonte externa pode executar codigo,
    entao o unpickler so aceita as tres classes do numpy necessarias para
    reconstruir um array. O resultado fica salvo em .npy (formato seguro).
    """
    npy_path = os.path.join(RAW_DIR, "Y.npy")
    if os.path.exists(npy_path):
        return np.load(npy_path)

    allowed = {("numpy.core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype")}

    class NumpyOnlyUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"classe bloqueada: {module}.{name}")
            if module == "numpy.core.multiarray":  # numpy 2 renomeou o modulo
                module = "numpy._core.multiarray"
            return super().find_class(module, name)

    pickle_path = os.path.join(RAW_DIR, "Y_pickle")
    urllib.request.urlretrieve(Y_URL, pickle_path)
    with open(pickle_path, "rb") as f:
        y = NumpyOnlyUnpickler(f, encoding="latin1").load()
    np.save(npy_path, y)
    os.remove(pickle_path)
    return y


def profile_correlation(a, b):
    """Pearson entre dois perfis de afinidade, so onde os dois foram medidos."""
    mask = ~np.isnan(a) & ~np.isnan(b)
    n = int(mask.sum())
    # muitos valores do KIBA ficam no mesmo patamar (pares sem atividade
    # relevante); se um perfil e constante, a correlacao nao e definida
    if n < MIN_COMMON_MEASURES or np.ptp(a[mask]) == 0 or np.ptp(b[mask]) == 0:
        return {"n_medidas_em_comum": n, "pearson_r": None}
    return {"n_medidas_em_comum": n, "pearson_r": round(float(pearsonr(a[mask], b[mask])[0]), 3)}


def profile_baseline(profiles, sim, rng, n_random=5000):
    """
    Referencia para interpretar a correlacao de um par: mediana da correlacao
    dos perfis entre cada item e seu vizinho mais proximo vs. entre pares
    aleatorios.
    """
    nn = np.argmax(sim, axis=1)
    nn_r = [profile_correlation(profiles[i], profiles[nn[i]])["pearson_r"]
            for i in range(len(profiles))]
    pairs = rng.integers(0, len(profiles), size=(n_random, 2))
    rnd_r = [profile_correlation(profiles[i], profiles[j])["pearson_r"]
             for i, j in pairs if i != j]
    nn_r = [r for r in nn_r if r is not None]
    rnd_r = [r for r in rnd_r if r is not None]
    return {
        "mediana_r_vizinho_mais_proximo": round(float(np.median(nn_r)), 3),
        "n_vizinhos_com_medidas_suficientes": len(nn_r),
        "mediana_r_pares_aleatorios": round(float(np.median(rnd_r)), 3),
        "n_pares_aleatorios": len(rnd_r),
    }


# ----------------------------------------------------------------- farmacos

def fetch_chembl_names(ids):
    path = os.path.join(RAW_DIR, "chembl_names.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    names = {}
    for start in range(0, len(ids), 200):
        query = urllib.parse.urlencode({
            "molecule_chembl_id__in": ",".join(ids[start:start + 200]),
            "only": "molecule_chembl_id,pref_name,max_phase", "limit": 1000})
        with urllib.request.urlopen(f"{CHEMBL_API}/molecule.json?{query}", timeout=60) as r:
            for m in json.load(r)["molecules"]:
                names[m["molecule_chembl_id"]] = {"pref_name": m["pref_name"],
                                                  "max_phase": m["max_phase"]}
    with open(path, "w") as f:
        json.dump(names, f, indent=1)
    return names


def drug_info(chembl_id):
    """Informacoes do PubChem (identidade, propriedades, descricao) e do ChEMBL (alvos)."""
    cids = fetch_json(f"{PUBCHEM_API}/compound/xref/RegistryID/{chembl_id}/cids/JSON",
                      f"pubchem_cid_{chembl_id}")
    cid = (cids.get("IdentifierList") or {}).get("CID", [None])[0]
    info = {"chembl_id": chembl_id, "pubchem_cid": cid}
    if cid:
        props = fetch_json(
            f"{PUBCHEM_API}/compound/cid/{cid}/property/"
            "Title,MolecularFormula,MolecularWeight,XLogP,TPSA,HBondDonorCount,"
            "HBondAcceptorCount,IUPACName/JSON", f"pubchem_props_{cid}")
        info["pubchem"] = (props.get("PropertyTable") or {}).get("Properties", [{}])[0]
        desc = fetch_json(f"{PUBCHEM_API}/compound/cid/{cid}/description/JSON",
                          f"pubchem_desc_{cid}")
        info["pubchem_descricoes"] = [
            {"texto": d["Description"], "fonte": d.get("DescriptionSourceName")}
            for d in (desc.get("InformationList") or {}).get("Information", [])
            if "Description" in d]
        info["pubchem_url"] = f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}"

    # alvos com atividade relevante (pChEMBL >= 6, ou seja, <= 1 uM) em humanos
    query = urllib.parse.urlencode({
        "molecule_chembl_id": chembl_id, "pchembl_value__gte": 6,
        "target_organism": "Homo sapiens", "limit": 1000,
        "only": "target_pref_name,target_chembl_id,standard_type,pchembl_value"})
    acts = fetch_json(f"{CHEMBL_API}/activity.json?{query}", f"chembl_act_{chembl_id}")
    best = {}
    for a in acts.get("activities", []):
        name, value = a["target_pref_name"], float(a["pchembl_value"])
        best[name] = max(best.get(name, 0), value)
    info["chembl_alvos_pchembl_6+"] = dict(sorted(best.items(), key=lambda kv: -kv[1]))
    info["chembl_url"] = f"https://www.ebi.ac.uk/chembl/compound_report_card/{chembl_id}/"
    return info


def analyze_drugs(rng):
    ids, emb = load_embeddings("drug")
    with open(os.path.join(EMBED_DIR, "drug_smiles.json")) as f:
        smiles = json.load(f)
    smi = [smiles[i] for i in ids]
    names = fetch_chembl_names(ids)
    name_of = lambda i: (names.get(ids[i]) or {}).get("pref_name")
    sim = cosine_matrix(emb)
    y = load_affinity_matrix()

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smi]
    idx = {cid: k for k, cid in enumerate(ids)}

    def describe_pair(i, j, motivo, detalhado=False):
        pair = {
            "motivo": motivo,
            "a": {"id": ids[i], "nome": name_of(i), "smiles": smi[i]},
            "b": {"id": ids[j], "nome": name_of(j), "smiles": smi[j]},
            "cosseno": round(float(sim[i, j]), 5),
            "posicao_de_b_entre_vizinhos_de_a": neighbor_rank(sim, i, j),
            "posicao_de_a_entre_vizinhos_de_b": neighbor_rank(sim, j, i),
            "tanimoto_morgan": round(DataStructs.TanimotoSimilarity(fps[i], fps[j]), 3),
            "perfil_afinidade_kiba": profile_correlation(y[i], y[j]),
        }
        if detalhado:
            pair["a"]["info"] = drug_info(ids[i])
            pair["b"]["info"] = drug_info(ids[j])
        return pair

    # visao geral do espaco
    iu = np.triu_indices(len(ids), 1)
    all_sims = sim[iu]
    same_smiles = np.array([smi[a] == smi[b] for a, b in zip(*iu)])
    sample = rng.choice(len(all_sims), 20000, replace=False)
    tan_random = [DataStructs.TanimotoSimilarity(fps[iu[0][k]], fps[iu[1][k]]) for k in sample]
    nn = np.argmax(sim, axis=1)
    tan_nn = [DataStructs.TanimotoSimilarity(fps[i], fps[nn[i]]) for i in range(len(ids))]

    overview = {
        "n_farmacos": len(ids),
        "n_smiles_distintos": len(set(smi)),
        "n_pares_smiles_identicos": int(same_smiles.sum()),
        "cosseno_minimo_entre_smiles_identicos": float(all_sims[same_smiles].min()),
        "cosseno_todos_pares": {"media": round(float(all_sims.mean()), 4),
                                "mediana": round(float(np.median(all_sims)), 4),
                                "minimo": round(float(all_sims.min()), 4)},
        "tanimoto_medio_vizinho_mais_proximo": round(float(np.mean(tan_nn)), 3),
        "tanimoto_medio_pares_aleatorios": round(float(np.mean(tan_random)), 3),
        "n_com_nome_chembl": sum(1 for v in names.values() if v["pref_name"]),
        "perfil_afinidade_referencia": profile_baseline(y, sim, rng),
    }

    # regra 1: par mais proximo com SMILES diferentes
    masked = np.where(same_smiles, -np.inf, all_sims)
    k = int(np.argmax(masked))
    closest = describe_pair(iu[0][k], iu[1][k],
                            "par mais proximo do dataset com SMILES diferentes", detalhado=True)

    # regra 2: vizinhos mutuos com nome
    named = [i for i in range(len(ids)) if name_of(i)]
    mutual = []
    for i in named:
        j = int(nn[i])
        if i < j and nn[j] == i and name_of(j) and smi[i] != smi[j]:
            mutual.append(describe_pair(i, j, "vizinhos mais proximos mutuos, ambos com nome"))
    mutual.sort(key=lambda p: -p["cosseno"])

    deep = [describe_pair(idx[a], idx[b], "aprofundamento (regra 2)", detalhado=True)
            for a, b in DRUG_DEEP_DIVE]

    # regra 3: contraste
    named_arr = np.array(named)
    sub = sim[np.ix_(named_arr, named_arr)]
    a, b = np.unravel_index(np.argmin(np.where(np.isfinite(sub), sub, np.inf)), sub.shape)
    far = describe_pair(named_arr[a], named_arr[b], "contraste: par menos similar entre os nomeados",
                        detalhado=True)

    return {"visao_geral": overview, "par_mais_proximo": closest,
            "vizinhos_mutuos_nomeados": mutual, "aprofundamento": deep, "contraste": far}


# ---------------------------------------------------------------- proteinas

def protein_info(accession):
    fields = "accession,gene_names,protein_name,length,cc_function,ft_domain,protein_families"
    entry = fetch_json(f"{UNIPROT_API}/{accession}.json?fields={fields}", f"uniprot_{accession}")
    desc = entry.get("proteinDescription", {}).get("recommendedName", {})
    function = [t["value"] for c in entry.get("comments", [])
                if c.get("commentType") == "FUNCTION" for t in c.get("texts", [])]
    domains = [{"nome": ft.get("description"),
                "inicio": ft["location"]["start"]["value"],
                "fim": ft["location"]["end"]["value"]}
               for ft in entry.get("features", []) if ft.get("type") == "Domain"]
    families = [t["value"] for c in entry.get("comments", [])
                if c.get("commentType") == "SIMILARITY" for t in c.get("texts", [])]
    return {
        "nome": desc.get("fullName", {}).get("value"),
        "gene": (entry.get("genes") or [{}])[0].get("geneName", {}).get("value"),
        "tamanho": entry.get("sequence", {}).get("length"),
        "familia_uniprot": families,
        "dominios": domains,
        "funcao": function,
        "uniprot_url": f"https://www.uniprot.org/uniprotkb/{accession}/entry",
    }


def sequence_identity(seq_a, seq_b):
    """
    Identidade de sequencia por alinhamento global (Needleman-Wunsch, BLOSUM62,
    gap aberto -10 / extensao -0,5, os padroes do EMBOSS needle).
    Identidade = posicoes identicas / comprimento do alinhamento (com gaps),
    como no EMBOSS. Uma 1a versao dividia pelo tamanho da sequencia menor, mas
    isso inflava pares de tamanhos muito diferentes (ex.: 424 x 4128 resid.
    dava 45%): o alinhamento espalha a sequencia curta pela longa e pesca
    residuos iguais isolados.
    """
    aligner = Align.PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score, aligner.extend_gap_score = -10, -0.5
    aligner.mode = "global"
    alignment = aligner.align(seq_a, seq_b)[0]
    return round(alignment.counts().identities / alignment.length, 3)


CATALYTIC_DOMAINS = ("Protein kinase", "PI3K/PI4K catalytic", "Histidine kinase", "Alpha-type protein kinase")


def truncation_vs_catalytic_domain(ids, seqs):
    """
    O ProtBERT so viu os primeiros 998 residuos: max_length=1000 inclui os
    tokens especiais [CLS] e [SEP]. Para cada proteina truncada, verifica onde
    fica o dominio catalitico segundo o UniProt: totalmente visto, cortado no
    meio ou totalmente fora do trecho que entrou no embedding.
    """
    limit = 998
    result = {"totalmente_dentro": [], "cortado_no_meio": [], "totalmente_fora": [],
              "sem_dominio_catalitico_anotado": []}
    for pid in ids:
        if len(seqs[pid]) <= limit:
            continue
        info = protein_info(pid)
        # JAKs tem "Protein kinase 1" (pseudoquinase) e "Protein kinase 2"
        domains = [d for d in info["dominios"] if (d["nome"] or "").startswith(CATALYTIC_DOMAINS)]
        label = f"{info['gene']} ({pid}, {len(seqs[pid])} aa)"
        if not domains:
            result["sem_dominio_catalitico_anotado"].append(label)
        elif all(d["inicio"] > limit for d in domains):
            result["totalmente_fora"].append(label)
        elif all(d["fim"] <= limit for d in domains):
            result["totalmente_dentro"].append(label)
        else:
            result["cortado_no_meio"].append(label)
    return result


def analyze_proteins(rng):
    ids, emb = load_embeddings("protein")
    with open(os.path.join(EMBED_DIR, "protein_sequences.json")) as f:
        seqs = json.load(f)
    with open(os.path.join(EMBED_DIR, "protein_properties.csv")) as f:
        props = {row["id"]: row for row in csv.DictReader(f)}
    sim = cosine_matrix(emb)
    y = load_affinity_matrix().T  # perfil de cada proteina = coluna de Y

    def describe_pair(i, j, motivo):
        a, b = ids[i], ids[j]
        return {
            "motivo": motivo,
            "a": {"id": a, "grupo_quinase": props[a]["kinase_group"],
                  "tamanho": len(seqs[a]), "info": protein_info(a)},
            "b": {"id": b, "grupo_quinase": props[b]["kinase_group"],
                  "tamanho": len(seqs[b]), "info": protein_info(b)},
            "cosseno": round(float(sim[i, j]), 5),
            "posicao_de_b_entre_vizinhos_de_a": neighbor_rank(sim, i, j),
            "posicao_de_a_entre_vizinhos_de_b": neighbor_rank(sim, j, i),
            "identidade_sequencia": sequence_identity(seqs[a], seqs[b]),
            "perfil_afinidade_kiba": profile_correlation(y[i], y[j]),
        }

    iu = np.triu_indices(len(ids), 1)
    all_sims = sim[iu]
    order = np.argsort(-all_sims)

    top = [describe_pair(iu[0][k], iu[1][k], f"{n + 1}o par mais proximo do dataset")
           for n, k in enumerate(order[:3])]

    group = [props[i]["kinase_group"] for i in ids]
    k_diff = next(k for k in order if group[iu[0][k]] != group[iu[1][k]])
    counter = describe_pair(iu[0][k_diff], iu[1][k_diff],
                            "par mais proximo com grupos de quinase diferentes")

    k_far = int(np.argmin(all_sims))
    far = describe_pair(iu[0][k_far], iu[1][k_far], "contraste: par menos similar")

    # referencia: identidade de sequencia do vizinho mais proximo vs. pares aleatorios
    nn = np.argmax(sim, axis=1)
    pairs = rng.choice(len(all_sims), 200, replace=False)
    overview = {
        "n_proteinas": len(ids),
        "cosseno_todos_pares": {"media": round(float(all_sims.mean()), 4),
                                "mediana": round(float(np.median(all_sims)), 4),
                                "minimo": round(float(all_sims.min()), 4)},
        "identidade_mediana_vizinho_mais_proximo": round(float(np.median(
            [sequence_identity(seqs[ids[i]], seqs[ids[nn[i]]]) for i in range(len(ids))])), 3),
        "identidade_mediana_200_pares_aleatorios": round(float(np.median(
            [sequence_identity(seqs[ids[iu[0][k]]], seqs[ids[iu[1][k]]]) for k in pairs])), 3),
        "perfil_afinidade_referencia": profile_baseline(y, sim, rng),
        "truncadas_x_dominio_catalitico": truncation_vs_catalytic_domain(ids, seqs),
    }
    return {"visao_geral": overview, "pares_mais_proximos": top,
            "contraexemplo": counter, "contraste": far}


# ------------------------------------------------------------------ grafico

def plot_pairs_on_umap(drug_result, protein_result, out_path):
    """
    Marca os pares escolhidos sobre o mapa UMAP ja calculado. No maximo 3 cores
    por painel: num scatter, mais do que isso deixa de ser distinguivel.
    """
    series = ["#2a78d6", "#eb6834", "#1baf7a"]
    ink, muted, base = "#0b0b0b", "#52514e", "#d4d3cd"

    def label(side, entity):
        if entity == "drug":
            # nome do PubChem (o ChEMBL grafa "PURVALANOLA"); sem nome, o ID
            title = (side.get("info") or {}).get("pubchem", {}).get("Title", "")
            return title if side.get("nome") and title else side["id"]
        return side["info"]["gene"] or side["id"]

    panels = [
        ("drug", "Fármacos (ChemBERTa)",
         [drug_result["par_mais_proximo"]] + drug_result["aprofundamento"]),
        ("protein", "Proteínas (ProtBERT)",
         protein_result["pares_mais_proximos"][:2] + [protein_result["contraexemplo"]]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, (entity, title, pairs) in zip(axes, panels):
        ids, _ = load_embeddings(entity)
        coords = np.load(os.path.join(EMBED_DIR, "reduced", f"{entity}_umap.npy"))
        pos = {pid: k for k, pid in enumerate(ids)}
        ax.scatter(coords[:, 0], coords[:, 1], s=6, color=base, lw=0, zorder=1)
        for color, pair in zip(series, pairs):
            pa, pb = coords[pos[pair["a"]["id"]]], coords[pos[pair["b"]["id"]]]
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=color, lw=1.2, zorder=2)
            name = f"{label(pair['a'], entity)} – {label(pair['b'], entity)}"
            ax.scatter([pa[0], pb[0]], [pa[1], pb[1]], s=60, color=color,
                       edgecolor="white", linewidth=2, zorder=3,
                       label=f"{name}  (cosseno {pair['cosseno']:.5f})")
            # rotulo direto: os pares costumam ficar sobrepostos no mapa
            ax.annotate(name, xy=pb, xytext=(8, -4), textcoords="offset points",
                        fontsize=8, color=ink, zorder=4,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
        ax.set_title(title, color=ink, fontsize=11, loc="left")
        ax.set_xticks([]), ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False,
                        fontsize=8.5, labelcolor=muted)
    fig.suptitle("Pares analisados sobre o mapa UMAP (cinza = demais itens do KIBA; pontos sobrepostos = par muito próximo também no mapa)",
                 color=ink, fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    rng = np.random.default_rng(42)
    drugs = analyze_drugs(rng)
    with open(os.path.join(RESULTS_DIR, "vizinhos_farmacos.json"), "w") as f:
        json.dump(drugs, f, indent=2, ensure_ascii=False)
    proteins = analyze_proteins(rng)
    with open(os.path.join(RESULTS_DIR, "vizinhos_proteinas.json"), "w") as f:
        json.dump(proteins, f, indent=2, ensure_ascii=False)
    plot_pairs_on_umap(drugs, proteins, os.path.join(RESULTS_DIR, "vizinhos_umap.png"))
    print(json.dumps({"farmacos": drugs["visao_geral"], "proteinas": proteins["visao_geral"]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
