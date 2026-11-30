"""
treina_modelo.py

Treina o preditor de afinidade fármaco-alvo (DTA) sobre os embeddings
pré-calculados por generate_Embeddings.py, e avalia nas divisões OFICIAIS do
DeepDTA, para que os números sejam diretamente comparáveis aos publicados.

A IDEIA DO EXPERIMENTO
O DeepDTA tem duas partes: (1) codificadores CNN que aprendem representações
de SMILES e de sequência do zero, e (2) uma cabeça densa que recebe as duas
representações concatenadas e prevê a afinidade. Este trabalho substitui
APENAS a parte (1), por ChemBERTa e ProtBERT pré-treinados e congelados. A
parte (2) é reproduzida igual à deles, de propósito: se a cabeça mudasse
junto, não daria para atribuir a diferença de desempenho à troca do
codificador.

CABEÇA REPRODUZIDA DO DEEPDTA (source/run_experiments.py, linhas 79-93):
    concat -> Dense(1024, relu) -> Dropout(0.1)
           -> Dense(1024, relu) -> Dropout(0.1)
           -> Dense(512, relu)  -> Dense(1)
    otimizador Adam, perda MSE, lr 0.001, 100 épocas, lote 256
    (hiperparâmetros conferidos em source/arguments.py)

DIVISÕES OFICIAIS (data/<dataset>/folds/)
    train_fold_setting1.txt: 5 listas de índices (a validação cruzada deles)
    test_fold_setting1.txt : 1 lista de índices
Os índices se referem à ordem de np.where(~np.isnan(Y)), que é como o próprio
DeepDTA enumera os pares medidos. Conferido: 5 x 19.709 + 19.709 = 118.254,
exatamente o número de pares medidos do KIBA, sem sobreposição.

PROTOCOLO ADOTADO
Treina nos folds 0-3 (78.836 pares), usa o fold 4 como validação para parada
antecipada, e reporta no fold de teste (19.709 pares), que nunca é visto
durante o treino. Com --cv, roda as 5 rotações e reporta média e desvio.

MÉTRICAS (as mesmas do DeepDTA)
    MSE: erro quadrático médio.
    CI (concordance index): entre todos os pares de pontos de teste cujos
        valores verdadeiros diferem, a fração em que o modelo ordenou certo,
        contando empate de previsão como meio acerto. 0,5 = aleatório.
        Implementação fiel à deles (cindex_score), calculada em blocos porque
        é O(n^2) em 19.709 pontos.

Como rodar:
    python treina_modelo.py                      # KIBA
    python treina_modelo.py --dataset davis
    python treina_modelo.py --cv                 # as 5 rotações

Entradas: embeddings/<...>/drug_embeddings.npy, protein_embeddings.npy,
          <dataset>_raw/Y.npy, <dataset>_raw/folds/*
Saídas:   resultados/treino_<dataset>.json  (métricas e configuração)
          resultados/predicoes_<dataset>.npz (previsões do teste)
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from generate_Embeddings import DATASETS

OUT_DIR = "resultados"
SEED = 0

# hiperparâmetros do DeepDTA (source/arguments.py)
LR = 0.001
N_EPOCAS = 100
LOTE = 256
DROPOUT = 0.1
PACIENCIA = 10          # parada antecipada: nosso acréscimo, para não
                        # desperdiçar época depois que a validação para de melhorar

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CabecaDeepDTA(nn.Module):
    """A cabeça densa do DeepDTA, sem alteração. Só a entrada muda de tamanho."""

    def __init__(self, dim_entrada):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(dim_entrada, 1024), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, x):
        return self.rede(x).squeeze(-1)


def concordance_index(y_true, y_pred, bloco=2000):
    """
    CI fiel ao cindex_score do DeepDTA: sobre os pares (i, j) com
    y_true[i] > y_true[j], conta 1 se y_pred[i] > y_pred[j] e 0,5 se empatam.

    Calculado em blocos: são ~19.709 pontos, logo ~194 milhões de pares, o que
    não cabe numa matriz só.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    acertos = 0.0
    total = 0.0
    for ini in range(0, len(y_true), bloco):
        fim = min(ini + bloco, len(y_true))
        dt = y_true[ini:fim, None] - y_true[None, :]   # (bloco, n)
        dp = y_pred[ini:fim, None] - y_pred[None, :]
        val = dt > 0                                    # só pares que diferem
        acertos += float(((dp > 0) & val).sum()) + 0.5 * float(((dp == 0) & val).sum())
        total += float(val.sum())
    return acertos / total if total else float("nan")


def monta_dados(dataset):
    cfg = DATASETS[dataset]
    emb_dir, raw_dir = cfg["out_dir"], cfg["data_dir"]

    D = np.load(os.path.join(emb_dir, "drug_embeddings.npy"))
    P = np.load(os.path.join(emb_dir, "protein_embeddings.npy"))
    Y = np.load(os.path.join(raw_dir, "Y.npy"))

    # mesma enumeração dos pares que o DeepDTA usa
    if cfg.get("log_afinidade"):
        # pKd = -log10(Kd / 1e9), igual ao DeepDTA. Ver comentario em DATASETS.
        Y = -np.log10(Y / 1e9)
        print("  alvos convertidos para pKd (o Davis vem em Kd bruto)")

    linhas, colunas = np.where(~np.isnan(Y))
    alvos = Y[linhas, colunas].astype(np.float32)
    print(f"  alvos: min {alvos.min():.2f} | mediana {np.median(alvos):.2f} "
          f"| max {alvos.max():.2f}")

    treino_folds = json.load(open(os.path.join(raw_dir, "folds", "train_fold_setting1.txt")))
    teste_idx = np.array(json.load(open(os.path.join(raw_dir, "folds", "test_fold_setting1.txt"))))

    # X é montado por indexação: o embedding de cada item existe uma só vez
    X = np.hstack([D[linhas], P[colunas]]).astype(np.float32)
    print(f"  pares: {len(alvos)} | entrada: {X.shape[1]} dims "
          f"({D.shape[1]} fármaco + {P.shape[1]} proteína)")
    print(f"  memória de X: {X.nbytes / 1e9:.2f} GB")
    return X, alvos, [np.array(f) for f in treino_folds], teste_idx


def treina_uma_rodada(X, y, idx_treino, idx_val, idx_teste, verbose=True):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # padronização ajustada SÓ no treino, para não vazar informação do teste
    mu = X[idx_treino].mean(0, keepdims=True)
    sd = X[idx_treino].std(0, keepdims=True) + 1e-8

    def tensor(idx):
        return (torch.from_numpy((X[idx] - mu) / sd),
                torch.from_numpy(y[idx]))

    Xtr, ytr = tensor(idx_treino)
    Xva, yva = tensor(idx_val)
    Xte, yte = tensor(idx_teste)

    modelo = CabecaDeepDTA(X.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(modelo.parameters(), lr=LR)
    perda_fn = nn.MSELoss()

    melhor_val, melhor_estado, epocas_sem_melhora, melhor_epoca = float("inf"), None, 0, 0
    for epoca in range(1, N_EPOCAS + 1):
        modelo.train()
        ordem = torch.randperm(len(Xtr))
        for i in range(0, len(ordem), LOTE):
            b = ordem[i:i + LOTE]
            xb, yb = Xtr[b].to(DEVICE), ytr[b].to(DEVICE)
            opt.zero_grad()
            perda_fn(modelo(xb), yb).backward()
            opt.step()

        modelo.eval()
        with torch.no_grad():
            pv = torch.cat([modelo(Xva[i:i + 4096].to(DEVICE)).cpu()
                            for i in range(0, len(Xva), 4096)])
            mse_val = float(((pv - yva) ** 2).mean())

        if mse_val < melhor_val - 1e-5:
            melhor_val, melhor_epoca, epocas_sem_melhora = mse_val, epoca, 0
            melhor_estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            epocas_sem_melhora += 1

        if verbose and (epoca % 10 == 0 or epoca == 1):
            print(f"    época {epoca:3d} | MSE validação {mse_val:.4f} "
                  f"(melhor {melhor_val:.4f} na época {melhor_epoca})", flush=True)

        if epocas_sem_melhora >= PACIENCIA:
            if verbose:
                print(f"    parada antecipada na época {epoca} "
                      f"(sem melhora há {PACIENCIA} épocas)")
            break

    modelo.load_state_dict(melhor_estado)
    modelo.eval()
    with torch.no_grad():
        pt = torch.cat([modelo(Xte[i:i + 4096].to(DEVICE)).cpu()
                        for i in range(0, len(Xte), 4096)]).numpy()

    # erro no proprio treino, para diagnostico de sobreajuste (pedido pelo
    # roteiro da secao 4). Calculado em modo eval, sem dropout.
    with torch.no_grad():
        ptr = torch.cat([modelo(Xtr[i:i + 4096].to(DEVICE)).cpu()
                         for i in range(0, len(Xtr), 4096)]).numpy()
    mse_treino = float(((ptr - ytr.numpy()) ** 2).mean())
    ci_treino = concordance_index(ytr.numpy(), ptr)

    yte_np = yte.numpy()
    return {
        "mse_treino": round(mse_treino, 4),
        "ci_treino": round(ci_treino, 4),
        "mse": round(float(((pt - yte_np) ** 2).mean()), 4),
        "ci": round(concordance_index(yte_np, pt), 4),
        "melhor_epoca": melhor_epoca,
        "mse_validacao": round(melhor_val, 4),
    }, pt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="kiba")
    ap.add_argument("--epocas", type=int, default=None,
                    help="limite de epocas. O default (100) e o do DeepDTA; "
                         "use mais se a melhor epoca estiver perto do limite, "
                         "o que indica treino interrompido antes da convergencia")
    ap.add_argument("--sufixo", default="",
                    help="sufixo no nome dos arquivos de saida, para nao "
                         "sobrescrever um resultado anterior")
    ap.add_argument("--cv", action="store_true",
                    help="roda as 5 rotações de validação e reporta média e desvio")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    global N_EPOCAS
    if args.epocas:
        N_EPOCAS = args.epocas
    print(f"Limite de epocas: {N_EPOCAS}" +
          ("" if N_EPOCAS == 100 else "  (o default do DeepDTA e 100)"), flush=True)

    print(f"Dataset: {args.dataset} | dispositivo: {DEVICE}")
    X, y, folds, idx_teste = monta_dados(args.dataset)

    t0 = time.time()
    rodadas = []
    rotacoes = range(5) if args.cv else [4]
    for k in rotacoes:
        idx_val = folds[k]
        idx_treino = np.concatenate([f for i, f in enumerate(folds) if i != k])
        print(f"\n  rotação com fold {k} como validação "
              f"({len(idx_treino)} treino / {len(idx_val)} validação / "
              f"{len(idx_teste)} teste)")
        r, pred = treina_uma_rodada(X, y, idx_treino, idx_val, idx_teste)
        r["fold_validacao"] = k
        print(f"    TESTE -> MSE {r['mse']} | CI {r['ci']}")
        rodadas.append(r)
        if k == rotacoes[-1]:
            np.savez(os.path.join(OUT_DIR, f"predicoes_{args.dataset}{args.sufixo}.npz"),
                     y_true=y[idx_teste], y_pred=pred)

    mses = [r["mse"] for r in rodadas]
    cis = [r["ci"] for r in rodadas]
    saida = {
        "dataset": args.dataset,
        "n_pares": int(len(y)),
        "dim_entrada": int(X.shape[1]),
        "cabeca": "DeepDTA: 1024-1024-512-1, dropout 0.1, Adam, MSE",
        "hiperparametros": {"lr": LR, "epocas_max": N_EPOCAS, "lote": LOTE,
                            "paciencia": PACIENCIA},
        "divisoes": "oficiais do DeepDTA (folds/setting1)",
        "rodadas": rodadas,
        "mse_medio": round(float(np.mean(mses)), 4),
        "ci_medio": round(float(np.mean(cis)), 4),
        "mse_desvio": round(float(np.std(mses)), 4) if len(mses) > 1 else None,
        "ci_desvio": round(float(np.std(cis)), 4) if len(cis) > 1 else None,
        "minutos": round((time.time() - t0) / 60, 1),
    }
    path = os.path.join(OUT_DIR, f"treino_{args.dataset}{args.sufixo}.json")
    json.dump(saida, open(path, "w"), indent=2, ensure_ascii=False)

    print("\n" + "=" * 62)
    print(f"RESULTADO ({args.dataset}, teste oficial, {len(idx_teste)} pares)")
    print(f"  MSE: {saida['mse_medio']}" +
          (f" ± {saida['mse_desvio']}" if saida["mse_desvio"] else ""))
    print(f"  CI : {saida['ci_medio']}" +
          (f" ± {saida['ci_desvio']}" if saida["ci_desvio"] else ""))
    print(f"  tempo: {saida['minutos']} min")
    print(f"\n  referência publicada do DeepDTA no KIBA: MSE 0,194 | CI 0,863")
    print(f"  (conferir no artigo antes de citar)")
    print(f"\nSalvo em {path}")


if __name__ == "__main__":
    main()
