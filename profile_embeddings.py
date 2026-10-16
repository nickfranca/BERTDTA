"""
profile_embeddings.py

Roda de novo a geracao de embeddings (mesmas funcoes de generate_Embeddings.py)
medindo o ambiente de execucao, como pedido pelo orientador:
    - % de uso de CPU (do processo e do sistema)
    - memoria RAM usada (pico do processo e do sistema)
    - memoria de video (se houver GPU CUDA)
    - tempo de cada etapa
    - armazenamento: tamanho dos embeddings, dos dados brutos e dos modelos

Os embeddings desta execucao vao para embeddings/profiling_run/ (nao sobrescreve
os originais) e, no final, sao comparados com os de embeddings/ para verificar
se a geracao e reprodutivel.

Como rodar:
    pip install psutil
    python profile_embeddings.py           # mede tudo (~30 min em CPU)
    python profile_embeddings.py --replot  # so regera o grafico a partir do CSV

Saidas:
    resultados/ambiente_execucao.json  -> resumo (hardware, tempos, picos, tamanhos)
    resultados/ambiente_timeline.csv   -> amostras de CPU/RAM a cada 0,5 s
    resultados/ambiente_timeline.png   -> grafico de CPU e RAM ao longo do tempo
"""

import csv
import json
import os
import platform
import threading
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import transformers
from transformers import AutoModel, AutoTokenizer, BertModel, BertTokenizer

import generate_Embeddings as ge

OUT_DIR = os.path.join("embeddings", "profiling_run")
RESULTS_DIR = "resultados"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

SAMPLE_INTERVAL_S = 0.5
N_CPUS = psutil.cpu_count(logical=True)
HF_CACHE = os.path.expanduser("~/.cache/huggingface/hub")


class ResourceMonitor:
    """Amostra CPU e RAM numa thread separada, marcando a etapa atual."""

    def __init__(self):
        self.proc = psutil.Process()
        self.samples = []
        self.stage = "inicio"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.t0 = time.perf_counter()

    def _run(self):
        # a primeira chamada de cpu_percent so inicializa o contador
        self.proc.cpu_percent(None)
        psutil.cpu_percent(None)
        while not self._stop.wait(SAMPLE_INTERVAL_S):
            vm = psutil.virtual_memory()
            self.samples.append({
                "t_s": round(time.perf_counter() - self.t0, 2),
                "etapa": self.stage,
                # cpu_percent do processo vai ate 100 * N_CPUS; normalizo para 0-100
                # (100% = todos os nucleos logicos ocupados)
                "cpu_processo_pct": round(self.proc.cpu_percent(None) / N_CPUS, 1),
                "cpu_sistema_pct": psutil.cpu_percent(None),
                "ram_processo_mb": round(self.proc.memory_info().rss / 2**20, 1),
                "ram_sistema_usada_mb": round((vm.total - vm.available) / 2**20, 1),
            })

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()


def dir_size_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total


def stage_summary(samples, stage, duration_s):
    rows = [s for s in samples if s["etapa"] == stage]
    if not rows:
        return {"duracao_s": round(duration_s, 1)}
    cpu = [r["cpu_processo_pct"] for r in rows]
    return {
        "duracao_s": round(duration_s, 1),
        "cpu_processo_media_pct": round(float(np.mean(cpu)), 1),
        "cpu_processo_pico_pct": round(float(np.max(cpu)), 1),
        "ram_processo_pico_mb": round(max(r["ram_processo_mb"] for r in rows), 1),
        "ram_sistema_pico_mb": round(max(r["ram_sistema_usada_mb"] for r in rows), 1),
    }


def gpu_peak_mb():
    if not torch.cuda.is_available():
        return None
    return {
        "alocada_pico_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "reservada_pico_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }


def compare_with_original(name, new_emb):
    """Compara com os embeddings gerados em agosto (embeddings/*.npy)."""
    path = os.path.join("embeddings", f"{name}_embeddings.npy")
    if not os.path.exists(path):
        return None
    old = np.load(path)
    if old.shape != new_emb.shape:
        return {"mesmo_shape": False}
    cos = np.sum(old * new_emb, axis=1) / (
        np.linalg.norm(old, axis=1) * np.linalg.norm(new_emb, axis=1)
    )
    return {
        "mesmo_shape": True,
        "max_diferenca_absoluta": float(np.abs(old - new_emb).max()),
        "cosseno_minimo": float(cos.min()),
        "cosseno_medio": float(cos.mean()),
    }


def plot_timeline(samples, stage_bounds, out_path):
    t = [s["t_s"] / 60 for s in samples]
    cpu = [s["cpu_processo_pct"] for s in samples]
    ram = [s["ram_processo_mb"] / 1024 for s in samples]

    line_color = "#2a78d6"
    ink, ink_muted, rule = "#0b0b0b", "#52514e", "#c3c2b7"
    long_stages = {"embeddings fármacos": "fármacos (ChemBERTa)",
                   "embeddings proteínas": "proteínas (ProtBERT)"}

    # CPU e RAM tem escalas diferentes: dois paineis empilhados com o mesmo eixo x
    # (em vez de um grafico com dois eixos y)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for ax, y, label in [(axes[0], cpu, "CPU do processo (%)"),
                         (axes[1], ram, "RAM do processo (GB)")]:
        # divisoria no inicio de cada etapa longa (as outras duram segundos)
        for stage, start, end in stage_bounds:
            if stage in long_stages:
                ax.axvline(start / 60, color=rule, lw=0.8, ls="--", zorder=1)
        ax.plot(t, y, color=line_color, lw=1.2, zorder=2)
        ax.set_ylabel(label, color=ink_muted)
        ax.grid(axis="y", color="#e2e1dc", lw=0.6)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(rule)
        ax.spines["bottom"].set_color(rule)
        ax.tick_params(colors=ink_muted, labelsize=9)
        ax.set_ylim(bottom=0)
    axes[0].set_ylim(0, 110)

    for stage, start, end in stage_bounds:
        if stage in long_stages:
            minutes = f"{(end - start) / 60:.1f}".replace(".", ",")
            # a etapa dos farmacos e curta: rotulo alinhado ao inicio dela;
            # a das proteinas, centralizado na faixa
            short = (end - start) < 0.2 * stage_bounds[-1][2]
            x = start / 60 + 0.15 if short else (start + end) / 120
            axes[0].text(x, 104, f"{long_stages[stage]}: {minutes} min",
                         ha="left" if short else "center", va="center",
                         fontsize=8.5, color=ink_muted)
    axes[0].text(t[-1], 56, f"{N_CPUS} núcleos lógicos = 100%", ha="right",
                 va="bottom", fontsize=8, color=ink_muted)
    axes[1].set_xlabel("Tempo (min)", color=ink_muted)
    fig.suptitle("Uso de CPU e RAM durante a geração dos embeddings",
                 color=ink, fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def replot_from_csv():
    """Regera o grafico a partir do CSV salvo, sem rodar os modelos de novo."""
    with open(os.path.join(RESULTS_DIR, "ambiente_timeline.csv")) as f:
        samples = [{**row, "t_s": float(row["t_s"]),
                    "cpu_processo_pct": float(row["cpu_processo_pct"]),
                    "ram_processo_mb": float(row["ram_processo_mb"])}
                   for row in csv.DictReader(f)]
    bounds = {}
    for s in samples:
        start, _ = bounds.get(s["etapa"], (s["t_s"], None))
        bounds[s["etapa"]] = (start, s["t_s"])
    stage_bounds = [(stage, start, end) for stage, (start, end) in bounds.items()]
    plot_timeline(samples, stage_bounds, os.path.join(RESULTS_DIR, "ambiente_timeline.png"))


def cpu_model_name():
    # platform.processor() devolve so a arquitetura ("x86_64") no Linux
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "desconhecido"


def main():
    monitor = ResourceMonitor()
    monitor.start()
    stage_bounds, durations = [], {}

    def run_stage(name, fn):
        monitor.stage = name
        start = time.perf_counter() - monitor.t0
        result = fn()
        end = time.perf_counter() - monitor.t0
        stage_bounds.append((name, start, end))
        durations[name] = end - start
        print(f"[{name}] {end - start:.1f} s")
        return result

    ligands, proteins = run_stage("carregar dados", ge.load_kiba_raw)

    # ChemBERTa
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    drug_tok, drug_model = run_stage("carregar ChemBERTa", lambda: (
        AutoTokenizer.from_pretrained(ge.CHEMBERTA_MODEL),
        AutoModel.from_pretrained(ge.CHEMBERTA_MODEL).to(ge.DEVICE).eval(),
    ))
    drug_ids, drug_emb = run_stage("embeddings fármacos", lambda: ge.generate_embeddings(
        ligands, drug_tok, drug_model, ge.MAX_LEN_DRUG, desc="ChemBERTa"))
    gpu_drug = gpu_peak_mb()
    del drug_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # ProtBERT (sem force_download: o modelo ja esta no cache local e o
    # tempo de download nao deve entrar na medicao)
    prot_tok, prot_model = run_stage("carregar ProtBERT", lambda: (
        BertTokenizer.from_pretrained(ge.PROTBERT_MODEL, do_lower_case=False),
        BertModel.from_pretrained(ge.PROTBERT_MODEL).to(ge.DEVICE).eval(),
    ))
    prot_ids, prot_emb = run_stage("embeddings proteínas", lambda: ge.generate_embeddings(
        proteins, prot_tok, prot_model, ge.MAX_LEN_PROTEIN,
        preprocess_fn=ge.preprocess_protein_sequence, desc="ProtBERT"))
    gpu_prot = gpu_peak_mb()

    def save():
        np.save(os.path.join(OUT_DIR, "drug_embeddings.npy"), drug_emb)
        np.save(os.path.join(OUT_DIR, "protein_embeddings.npy"), prot_emb)
        with open(os.path.join(OUT_DIR, "drug_ids.json"), "w") as f:
            json.dump(drug_ids, f)
        with open(os.path.join(OUT_DIR, "protein_ids.json"), "w") as f:
            json.dump(prot_ids, f)
    run_stage("salvar", save)

    monitor.stop()
    samples = monitor.samples
    total_s = time.perf_counter() - monitor.t0

    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(os.getcwd())
    file_size = lambda p: os.path.getsize(p)
    report = {
        "data_execucao": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": {
            "cpu": cpu_model_name(),
            "nucleos_fisicos": psutil.cpu_count(logical=False),
            "nucleos_logicos": N_CPUS,
            "ram_total_gb": round(vm.total / 2**30, 1),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "disco_total_gb": round(disk.total / 2**30, 1),
        },
        "software": {
            "sistema": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "dispositivo": str(ge.DEVICE),
            "threads_torch": torch.get_num_threads(),
            "batch_size": ge.BATCH_SIZE,
        },
        "tempo_total_s": round(total_s, 1),
        "etapas": {name: stage_summary(samples, name, d) for name, d in durations.items()},
        "geral": {
            "cpu_processo_media_pct": round(float(np.mean([s["cpu_processo_pct"] for s in samples])), 1),
            "ram_processo_pico_mb": max(s["ram_processo_mb"] for s in samples),
            "ram_sistema_pico_mb": max(s["ram_sistema_usada_mb"] for s in samples),
        },
        "memoria_video": {
            "chemberta": gpu_drug,
            "protbert": gpu_prot,
            "observacao": None if torch.cuda.is_available()
            else "sem GPU CUDA nesta maquina: tudo rodou em CPU",
        },
        "armazenamento_bytes": {
            "drug_embeddings.npy": file_size(os.path.join(OUT_DIR, "drug_embeddings.npy")),
            "protein_embeddings.npy": file_size(os.path.join(OUT_DIR, "protein_embeddings.npy")),
            "ids_json": file_size(os.path.join(OUT_DIR, "drug_ids.json"))
                        + file_size(os.path.join(OUT_DIR, "protein_ids.json")),
            "pasta_embeddings_original_completa": dir_size_bytes("embeddings")
                        - dir_size_bytes(OUT_DIR),
            "dados_brutos_kiba_raw": dir_size_bytes(ge.DATA_DIR),
            "modelo_chemberta_cache": dir_size_bytes(
                os.path.join(HF_CACHE, "models--seyonec--ChemBERTa-zinc-base-v1")),
            "modelo_protbert_cache": dir_size_bytes(
                os.path.join(HF_CACHE, "models--Rostlab--prot_bert")),
        },
        "shapes": {"drug": list(drug_emb.shape), "protein": list(prot_emb.shape),
                   "dtype": str(drug_emb.dtype)},
        "reprodutibilidade": {
            "drug": compare_with_original("drug", drug_emb),
            "protein": compare_with_original("protein", prot_emb),
        },
    }

    with open(os.path.join(RESULTS_DIR, "ambiente_execucao.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(os.path.join(RESULTS_DIR, "ambiente_timeline.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(samples[0].keys()))
        writer.writeheader()
        writer.writerows(samples)
    plot_timeline(samples, stage_bounds, os.path.join(RESULTS_DIR, "ambiente_timeline.png"))

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import sys
    if "--replot" in sys.argv:
        replot_from_csv()
    else:
        main()
