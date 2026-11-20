"""
compara_pooling.py

Decisao 2 da secao 3.4: o embedding de uma molecula e obtido juntando os
vetores de todos os tokens em um so. Ha duas estrategias usuais:

    (a) MEDIA dos vetores de todos os tokens validos  <- usada no projeto
    (b) vetor do token especial inicial <s>            <- alternativa

As duas NAO sao equivalentes: o cosseno entre elas, para a mesma molecula, e
~0,54 (medido em 05/11/2026). Isso e MENOS parecido que dois farmacos
aleatorios do dataset entre si (0,894). Ou seja, a escolha muda a
representacao mais do que trocar de molecula.

POR QUE NAO DA PARA ESCOLHER "PELO COSSENO MAIS PROXIMO DE 1":
cosseno e sempre comparacao entre DUAS coisas, e nao existe um "vetor
correto" da molecula para servir de alvo. Comparar (a) com (b) da um unico
numero, nao um vencedor.

CRITERIO ADOTADO: comparar cada estrategia com uma VERDADE EXTERNA, usando as
mesmas medidas da analise de vizinhos de 15/10:

    1. Tanimoto do vizinho mais proximo (Morgan r=2, 2048 bits).
       Mede: "os vizinhos no embedding sao estruturalmente parecidos?"
    2. Correlacao de Spearman entre cosseno e Tanimoto em pares aleatorios.
       Mede: "quando o embedding diz 'parecido', a estrutura concorda?"
    3. Correlacao dos perfis de afinidade no KIBA entre vizinhos mais
       proximos. Mede: "os vizinhos se ligam as mesmas proteinas?"

    Em todas, maior = melhor, e cada uma vem com a linha de base de pares
    aleatorios, para dar escala.

RESSALVA: estas sao medidas PROXY. Elas indicam qual representacao organiza
melhor o espaco, mas a resposta definitiva para a tarefa de DTA so vem do
treino do modelo com cada versao. O resultado daqui serve para escolher qual
levar ao treino primeiro, e entra no TCC como justificativa da escolha.

Eficiencia: as duas estrategias saem do MESMO passo adiante (forward) do
modelo, entao gerar as duas custa praticamente o mesmo que gerar uma.

Como rodar:
    python compara_pooling.py

Entradas:  embeddings/drug_smiles.json, embeddings/drug_ids.json
           kiba_raw/Y.npy (gerado por analise_vizinhos.py)
Saidas:    embeddings/drug_embeddings_cls.npy   (estrategia b)
           resultados/compara_pooling.json
"""

import json
import os

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

RDLogger.DisableLog("rdApp.*")

EMBED_DIR = "embeddings"
RAW_DIR = "kiba_raw"
OUT_DIR = "resultados"

# Checkpoint, revisao e limite vem de generate_Embeddings.py -- fonte unica.
# Antes estavam duplicados aqui, e quando MAX_LEN_DRUG subiu de 128 para 512
# (14/11) este script ficou medindo uma configuracao que o projeto nao usava
# mais. Importar evita que isso volte a acontecer.
from generate_Embeddings import (  # noqa: E402
    CHEMBERTA_MODEL, CHEMBERTA_REVISION, MAX_LEN_DRUG, BATCH_SIZE,
)

N_RANDOM_PAIRS = 20000   # para a correlacao cosseno x Tanimoto
MIN_COMMON = 10          # minimo de medidas em comum no KIBA
SEED = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def embed_all(smiles_list, tokenizer, model):
    """
    Um unico forward por lote, duas estrategias de agregacao.

    mean: media ponderada pela attention_mask. Inclui os tokens especiais
          <s> e </s> (mascara = 1 neles) e exclui o preenchimento <pad>
          (mascara = 0). Mantido assim de proposito: medido em 05/11/2026
          que excluir os especiais muda o vetor em cosseno 0,9984, ou seja,
          diferenca minima -- nao justifica regerar os embeddings oficiais.
    cls:  vetor da primeira posicao, que e sempre o token <s>.
    """
    means, means_nosp, clss = [], [], []
    for start in tqdm(range(0, len(smiles_list), BATCH_SIZE), desc="ChemBERTa"):
        batch = smiles_list[start:start + BATCH_SIZE]
        enc = tokenizer(
            batch, padding=True, truncation=True,
            max_length=MAX_LEN_DRUG, return_tensors="pt",
        ).to(DEVICE)
        h = model(**enc).last_hidden_state

        mask = enc["attention_mask"].unsqueeze(-1).float()
        means.append(((h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).cpu().numpy())

        # mesma media, mas excluindo tambem <s> e </s>
        especiais = torch.isin(
            enc["input_ids"], torch.tensor(tokenizer.all_special_ids, device=h.device)
        ).unsqueeze(-1).float()
        m2 = mask * (1 - especiais)
        means_nosp.append(((h * m2).sum(1) / m2.sum(1).clamp(min=1e-9)).cpu().numpy())

        clss.append(h[:, 0].cpu().numpy())

    return np.concatenate(means), np.concatenate(means_nosp), np.concatenate(clss)


def cosine_matrix(emb):
    normed = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sim = normed @ normed.T
    np.fill_diagonal(sim, -np.inf)   # nao deixa o item ser vizinho de si mesmo
    return sim


def evaluate(emb, fps, profiles, rng, label):
    """As tres medidas de qualidade, com linha de base aleatoria."""
    sim = cosine_matrix(emb)
    n = len(emb)
    nn = sim.argmax(axis=1)

    # 1. Tanimoto do vizinho mais proximo vs. pares aleatorios
    tan_nn = [DataStructs.TanimotoSimilarity(fps[i], fps[nn[i]]) for i in range(n)]
    pairs = rng.integers(0, n, size=(N_RANDOM_PAIRS, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    tan_rand = [DataStructs.TanimotoSimilarity(fps[a], fps[b]) for a, b in pairs]

    # 2. Spearman entre cosseno e Tanimoto nos mesmos pares aleatorios
    cos_rand = [float(sim[a, b]) for a, b in pairs]
    rho = spearmanr(cos_rand, tan_rand).statistic

    # 3. Correlacao dos perfis de afinidade no KIBA
    def profile_r(i, j):
        a, b = profiles[i], profiles[j]
        m = ~np.isnan(a) & ~np.isnan(b)
        if m.sum() < MIN_COMMON or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0:
            return None
        return float(pearsonr(a[m], b[m])[0])

    r_nn = [r for r in (profile_r(i, nn[i]) for i in range(n)) if r is not None]
    r_rand = [r for r in (profile_r(a, b) for a, b in pairs[:5000]) if r is not None]

    return {
        "estrategia": label,
        "dim": int(emb.shape[1]),
        "tanimoto_vizinho_medio": round(float(np.mean(tan_nn)), 4),
        "tanimoto_aleatorio_medio": round(float(np.mean(tan_rand)), 4),
        "spearman_cosseno_x_tanimoto": round(float(rho), 4),
        "perfil_kiba_vizinho_mediana": round(float(np.median(r_nn)), 4),
        "perfil_kiba_aleatorio_mediana": round(float(np.median(r_rand)), 4),
        "n_pares_com_perfil_vizinho": len(r_nn),
        "cosseno_medio_todos_os_pares": round(
            float(np.mean(cosine_matrix(emb)[np.triu_indices(len(emb), 1)])), 4
        ),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    ids = json.load(open(os.path.join(EMBED_DIR, "drug_ids.json")))
    smiles_map = json.load(open(os.path.join(EMBED_DIR, "drug_smiles.json")))
    smiles = [smiles_map[i] for i in ids]
    Y = np.load(os.path.join(RAW_DIR, "Y.npy"))
    print(f"Farmacos: {len(ids)} | matriz Y: {Y.shape}")

    print(f"\nCarregando ChemBERTa (revisao {CHEMBERTA_REVISION[:7]})...")
    tok = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL, revision=CHEMBERTA_REVISION)
    model = AutoModel.from_pretrained(
        CHEMBERTA_MODEL, revision=CHEMBERTA_REVISION
    ).to(DEVICE).eval()

    emb_mean, emb_mean_nosp, emb_cls = embed_all(smiles, tok, model)

    # confere que a estrategia (a) reproduz o embedding oficial do projeto
    oficial = np.load(os.path.join(EMBED_DIR, "drug_embeddings.npy"))
    desvio = float(np.abs(emb_mean - oficial).max())
    print(f"\nReproducao do embedding oficial (media): desvio maximo {desvio:.2e}")

    np.save(os.path.join(EMBED_DIR, "drug_embeddings_cls.npy"), emb_cls)

    # Cossenos POR MOLECULA, agregados sobre as 2111.
    # Antes estes dois numeros vinham de UMA molecula so (a primeira do
    # dataset) -- erro corrigido em 15/11/2026. Um valor de n=1 nao pode ser
    # reportado como caracteristica do conjunto.
    def cos_par(a, b):
        na = a / np.linalg.norm(a, axis=1, keepdims=True)
        nb = b / np.linalg.norm(b, axis=1, keepdims=True)
        return (na * nb).sum(1)

    pares_cos = {
        "media_com_especiais_x_media_sem_especiais": cos_par(emb_mean, emb_mean_nosp),
        "media_x_token_inicial": cos_par(emb_mean, emb_cls),
    }
    cos_stats = {
        k: {
            "n": int(len(v)),
            "mediana": round(float(np.median(v)), 4),
            "media": round(float(np.mean(v)), 4),
            "minimo": round(float(np.min(v)), 4),
            "maximo": round(float(np.max(v)), 4),
            "desvio_padrao": round(float(np.std(v)), 4),
        }
        for k, v in pares_cos.items()
    }
    print("\nCossenos por molecula (agregados sobre as 2111):")
    for k, s in cos_stats.items():
        print(f"  {k}")
        print(f"    mediana {s['mediana']} | media {s['media']} | "
              f"min {s['minimo']} | max {s['maximo']} | dp {s['desvio_padrao']}")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    profiles = [Y[i] for i in range(len(ids))]

    resultados = []
    for emb, label in ((emb_mean, "media dos tokens"),
                       (emb_mean_nosp, "media sem os tokens especiais"),
                       (emb_cls, "token <s>")):
        print(f"\nAvaliando: {label}")
        rng = np.random.default_rng(SEED)   # mesmos pares para as duas
        resultados.append(evaluate(emb, fps, profiles, rng, label))

    saida = {
        "checkpoint": CHEMBERTA_MODEL,
        "revisao": CHEMBERTA_REVISION,
        "n_farmacos": len(ids),
        "max_len_drug": MAX_LEN_DRUG,
        "reproducao_oficial_desvio_max": desvio,
        "cosseno_por_molecula": cos_stats,
        "criterio": (
            "maior = melhor em todas as medidas; nao se usa 'cosseno mais "
            "proximo de 1' porque nao existe vetor de referencia da molecula"
        ),
        "resultados": resultados,
    }
    path = os.path.join(OUT_DIR, "compara_pooling.json")
    json.dump(saida, open(path, "w"), indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    for r in resultados:
        print(f"\n{r['estrategia']}  (dim {r['dim']})")
        print(f"  Tanimoto do vizinho:      {r['tanimoto_vizinho_medio']:.3f}"
              f"   (aleatorio {r['tanimoto_aleatorio_medio']:.3f})")
        print(f"  Spearman cosseno x Tani:  {r['spearman_cosseno_x_tanimoto']:.3f}")
        print(f"  Perfil KIBA do vizinho:   {r['perfil_kiba_vizinho_mediana']:.3f}"
              f"   (aleatorio {r['perfil_kiba_aleatorio_mediana']:.3f})")
        print(f"  Cosseno medio geral:      {r['cosseno_medio_todos_os_pares']:.3f}")
    print(f"\nSalvo em {path}")


if __name__ == "__main__":
    main()
