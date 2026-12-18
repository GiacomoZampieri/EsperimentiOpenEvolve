"""
Per-query significance tests between re-ranking programs.

For every program and dataset it computes the score of EACH QUERY
  - text:   0.8 * Recall@100 + 0.2 * nDCG@10 (the objective of the evolution)
  - images: (AP Medium + AP Hard) / 2 (Holidays: plain AP)
and compares two programs on the same queries with
  - mean difference and 95% bootstrap confidence interval (10,000 resamples of the queries)
  - paired t-test and Wilcoxon signed-rank test (two-sided)
  - wins / ties / losses (queries where A is better / equal / worse than B)
P-values are corrected for the number of comparisons with Holm's method.

Comparisons: every program against the cosine first stage, and the reference program
(--ref, default: the last program given) against every other program.

Usage (from maxsim_exp):
    uv run --project ~/hdd/openevolve --with scipy python significance.py \
        seed_colbert.py out_opus/best/best_program.py out_opus_img/best/best_program.py \
        out_multi/best/best_program.py out_multi_prune/best/best_program.py
Options:
    --sets  domain:dataset list (default: dev + held-out of both domains)
    --ref   program label to compare against all others (default: last program)
    --out   output prefix (default significance)
Per-query scores are cached in <out>_cache/, so a second run with other comparisons is fast.
"""
import argparse
import csv
import importlib.util
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluator as ev_text     # noqa: E402
import evaluator_img as ev_img  # noqa: E402

DEFAULT_SETS = "text:nfcorpus,text:scifact,text:scidocs,img:roxford5k,img:rparis6k,img:holidays"


def per_query_text(ranked, data):
    out = []
    for qi, qid in enumerate(data["query_ids"]):
        rel = {d: r for d, r in data["qrels"][qid].items() if r > 0}
        if not rel:
            continue
        docs = [d for d in ranked[qi] if d != qid][:ev_text.K_RECALL]
        dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(docs[:ev_text.K_NDCG]))
        ideal = sorted(rel.values(), reverse=True)[:ev_text.K_NDCG]
        idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        rec = len(set(docs) & set(rel)) / len(rel)
        out.append(0.8 * rec + 0.2 * ndcg)
    return np.array(out)


def per_query_img(ranked, data):
    out = []
    for r, g in zip(ranked, data["gnd"]):
        e, h, j = g["easy"], g["hard"], g["junk"]
        m = ev_img.average_precision(r, e + h, j)
        hh = ev_img.average_precision(r, h, j + e)
        vals = [v for v in (m, hh) if not np.isnan(v)]
        out.append(np.mean(vals) if vals else np.nan)
    return np.array(out)


def scores(label, path, domain, ds, cache_dir):
    f = os.path.join(cache_dir, f"{label}__{ds}.npy")
    if os.path.exists(f):
        return np.load(f)
    mod = ev_text if domain == "text" else ev_img
    data = mod.load(ds)
    fn = None
    if path is not None:
        spec = importlib.util.spec_from_file_location(f"p_{label}", path)
        prog = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prog)
        fn = prog.rerank
    ranked = mod.run(fn, data)
    s = per_query_text(ranked, data) if domain == "text" else per_query_img(ranked, data)
    np.save(f, s)
    return s


def compare(a, b, rng):
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    d = a - b
    res = {"n": len(d), "mean_a": a.mean(), "mean_b": b.mean(), "diff": d.mean(),
           "wins": int((d > 1e-12).sum()), "ties": int((np.abs(d) <= 1e-12).sum()),
           "losses": int((d < -1e-12).sum())}
    boots = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    res["ci_low"], res["ci_high"] = np.percentile(boots, [2.5, 97.5])
    try:
        from scipy import stats
        res["p_t"] = float(stats.ttest_rel(a, b).pvalue) if d.std() > 0 else 1.0
        res["p_w"] = float(stats.wilcoxon(a, b).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    except ImportError:
        res["p_t"] = res["p_w"] = float("nan")
    return res


def holm(pvals):
    p = np.array([1.0 if np.isnan(x) else x for x in pvals])
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def label(path):
    parts = os.path.normpath(path).split(os.sep)
    return parts[-3] if len(parts) >= 3 and parts[-2] == "best" else os.path.splitext(parts[-1])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("programs", nargs="+")
    ap.add_argument("--sets", default=DEFAULT_SETS)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--out", default="significance")
    args = ap.parse_args()
    sets = [s.strip().split(":", 1) for s in args.sets.split(",") if s.strip()]
    progs = {label(p): p for p in args.programs}
    ref = args.ref or label(args.programs[-1])
    cache = args.out + "_cache"
    os.makedirs(cache, exist_ok=True)
    rng = np.random.default_rng(0)

    S = {}
    for domain, ds in sets:
        S[("cosine", ds)] = scores("cosine", None, domain, ds, cache)
        for name, path in progs.items():
            print(f"[{ds}] {name}", flush=True)
            S[(name, ds)] = scores(name, path, domain, ds, cache)

    pairs = [(name, "cosine") for name in progs] + [(ref, name) for name in progs if name != ref]
    rows = []
    for a, b in pairs:
        for domain, ds in sets:
            rows.append({"A": a, "B": b, "dataset": ds, **compare(S[(a, ds)], S[(b, ds)], rng)})
    for key in ("p_t", "p_w"):
        adj = holm([r[key] for r in rows])
        for r, v in zip(rows, adj):
            r[key + "_holm"] = v
    for r in rows:
        p = r["p_w_holm"]
        r["sig"] = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."

    cols = ["A", "B", "dataset", "n", "mean_a", "mean_b", "diff", "ci_low", "ci_high",
            "wins", "ties", "losses", "p_t", "p_w", "p_t_holm", "p_w_holm", "sig"]
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.4f}"
        return str(v)

    md = ["| A | B | dataset | n | mean A | mean B | diff | 95% CI | W/T/L | p Wilcoxon (Holm) | p t-test (Holm) | |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['A']} | {r['B']} | {r['dataset']} | {r['n']} | {fmt(r['mean_a'])} | {fmt(r['mean_b'])} | "
                  f"{fmt(r['diff'])} | [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | "
                  f"{r['wins']}/{r['ties']}/{r['losses']} | {fmt(r['p_w_holm'])} | {fmt(r['p_t_holm'])} | {r['sig']} |")
    md.append("\nsig: Wilcoxon p after Holm correction: *** < 0.001, ** < 0.01, * < 0.05, n.s. = not significant.")
    open(args.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nsaved {args.out}.csv and {args.out}.md (per-query scores cached in {cache}/)")


if __name__ == "__main__":
    main()
