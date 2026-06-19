"""
evaluate.py
-----------
Script de avaliacao para o trabalho pratico de IA (FACOM/UFMS, 2026/1).

Le um arquivo ou DIRETÓRIO de qrels (relevance judgments) e um ou mais 
arquivos de run no formato TREC, e reporta P@k, R@k, MAP e nDCG@k para cada sistema.
Realiza automaticamente o teste de Wilcoxon (nDCG@k) comparando o primeiro run 
(baseline) contra os demais.

Uso:
    python evaluate.py --qrels ../eval/qrels_folder --runs ../runs/bm25.trec ../runs/knn.trec --k 10

Dependencias:
    pip install pandas numpy scipy
"""
from __future__ import annotations

import argparse
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon


# ---------------------------------------------------------------------------
# Leitura de arquivos
# ---------------------------------------------------------------------------

def read_qrels(path: Path):
    """Le qrels no formato TREC. Aceita um arquivo unico ou um diretorio."""
    qrels = defaultdict(dict)
    
    if path.is_file():
        files_to_read = [path]
    elif path.is_dir():
        # Pega todos os tsv ou txt na pasta
        files_to_read = list(path.glob("*.tsv")) + list(path.glob("*.txt"))
    else:
        files_to_read = []

    for file_path in files_to_read:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 4:
                    continue
                qid, _, docid, rel = parts[0], parts[1], parts[2], int(parts[3])
                qrels[qid][docid] = rel
                
    return qrels


def read_run(path: Path):
    """Le run no formato TREC: qid Q0 doc_id rank score system."""
    run = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            qid, _, docid, rank, score = parts[0], parts[1], parts[2], int(parts[3]), float(parts[4])
            run[qid].append((rank, score, docid))
    # ordena por rank (caso o arquivo nao venha ordenado)
    for qid in run:
        run[qid].sort(key=lambda x: x[0])
    return run


# ---------------------------------------------------------------------------
# Metricas
# ---------------------------------------------------------------------------

def precision_at_k(ranked_docs, qrels_q, k):
    if not ranked_docs:
        return 0.0
    top = ranked_docs[:k]
    rel = sum(1 for d in top if qrels_q.get(d, 0) > 0)
    return rel / k


def recall_at_k(ranked_docs, qrels_q, k):
    total_rel = sum(1 for v in qrels_q.values() if v > 0)
    if total_rel == 0:
        return 0.0
    top = ranked_docs[:k]
    rel = sum(1 for d in top if qrels_q.get(d, 0) > 0)
    return rel / total_rel


def average_precision(ranked_docs, qrels_q):
    total_rel = sum(1 for v in qrels_q.values() if v > 0)
    if total_rel == 0:
        return 0.0
    score = 0.0
    hits = 0
    for i, d in enumerate(ranked_docs, 1):
        if qrels_q.get(d, 0) > 0:
            hits += 1
            score += hits / i
    return score / total_rel


def dcg(rels):
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels))


def ndcg_at_k(ranked_docs, qrels_q, k):
    top = ranked_docs[:k]
    gains = [qrels_q.get(d, 0) for d in top]
    ideal = sorted(qrels_q.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    if idcg == 0:
        return 0.0
    return dcg(gains) / idcg


# ---------------------------------------------------------------------------
# Avaliacao
# ---------------------------------------------------------------------------

def evaluate(qrels, run, k):
    rows = []
    qids = sorted(set(qrels.keys()) & set(run.keys()))
    for qid in qids:
        ranked = [docid for _, _, docid in run[qid]]
        rows.append({
            "qid": qid,
            f"P@{k}": precision_at_k(ranked, qrels[qid], k),
            f"R@{k}": recall_at_k(ranked, qrels[qid], k),
            "AP": average_precision(ranked, qrels[qid]),
            f"nDCG@{k}": ndcg_at_k(ranked, qrels[qid], k),
        })
    df = pd.DataFrame(rows)
    return df


def main():
    ap = argparse.ArgumentParser(description="Avaliacao IR com Wilcoxon automatico.")
    ap.add_argument("--qrels", required=True, type=Path, help="Arquivo ou pasta com os qrels")
    ap.add_argument("--runs", required=True, type=Path, nargs="+", help="Arquivos TREC dos modelos (coloque o baseline primeiro)")
    ap.add_argument("--k", type=int, default=10, help="Corte K para P@k, R@k e nDCG@k")
    args = ap.parse_args()

    qrels = read_qrels(args.qrels)
    if not qrels:
        print(f"[erro] qrels vazio ou caminho invalido em {args.qrels}", file=sys.stderr)
        sys.exit(1)

    summary = []
    run_dfs = {}  # Guarda o dataframe de cada run para o teste estatistico

    for run_path in args.runs:
        run = read_run(run_path)
        df = evaluate(qrels, run, args.k)
        if df.empty:
            print(f"[aviso] sem queries em comum entre qrels e {run_path.name}")
            continue
        
        run_dfs[run_path.stem] = df
        
        print(f"\n=== {run_path.name} ===")
        print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        means = df.mean(numeric_only=True)
        print("\nMedias:")
        print(means.to_string(float_format=lambda x: f"{x:.4f}"))
        summary.append({
            "system": run_path.stem,
            **{k: float(v) for k, v in means.items()},
        })

    if summary:
        print("\n" + "="*50)
        print("=== RESUMO GLOBAL (MÉDIAS) ===")
        print("="*50)
        sm = pd.DataFrame(summary)
        print(sm.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # -----------------------------------------------------------------------
    # Teste Estatistico (Wilcoxon Signed-Rank Test)
    # -----------------------------------------------------------------------
    if len(args.runs) > 1:
        print("\n" + "="*50)
        print(f"=== TESTE DE SIGNIFICÂNCIA ESTATÍSTICA (Wilcoxon) ===")
        print("="*50)
        
        baseline_name = args.runs[0].stem
        metric = f"nDCG@{args.k}"
        
        print(f"Métrica base : {metric}")
        print(f"Baseline     : {baseline_name} (primeiro argumento passado)")
        print("-" * 50)

        df_base = run_dfs[baseline_name]

        for other_path in args.runs[1:]:
            other_name = other_path.stem
            
            if other_name not in run_dfs:
                continue
                
            df_other = run_dfs[other_name]

            # Merge por 'qid' garante que estamos pareando a mesma consulta
            merged = pd.merge(df_base, df_other, on="qid", suffixes=('_base', '_other'))
            
            x = merged[f"{metric}_base"]
            y = merged[f"{metric}_other"]

            # Wilcoxon requer variancia entre as amostras. Se forem identicas, p=1.0
            if x.equals(y):
                p_val = 1.0
                sig = "NÃO"
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    stat, p_val = wilcoxon(x, y)

            sig = "SIM" if p_val < 0.05 else "NÃO"
            
            print(f"Comparando: {baseline_name} vs {other_name}")
            print(f"  -> p-value = {p_val:.5f} | Significativo (p < 0.05)? {sig}\n")

if __name__ == "__main__":
    main()