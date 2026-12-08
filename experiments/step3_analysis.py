"""Step 3 analysis (ANALYSIS_PLAN.md section 4). Writes results/step3_analysis.json and prints the main tables."""
import json, os, collections
import numpy as np
from common import *
from rescore import ctx, matched
rng = np.random.default_rng(0); B = 5000
MODELS = ["qwen2.5-coder-7b", "llama3.1-8b", "qwen3-8b"]; SETS = ["none_k0", "bm25_paper_k1", "dense_k1", "oracle_k1"]; MET = ["halluc", "domain", "exact", "equiv"]
def bs(x):
    x = np.asarray(x, float); n = len(x); b = x[rng.integers(0, n, (B, n))].mean(1)
    return [round(100 * float(x.mean()), 1), round(100 * float(np.percentile(b, 2.5)), 1), round(100 * float(np.percentile(b, 97.5)), 1)]
def load(m, run, hub, s):
    db, qs, sc, G = ctx(hub); g = G["primary"]; out = {}
    for l in open(os.path.join(RES, "main", f"{m}_{run}", f"llm_{hub}_{s}.jsonl")):
        r = json.loads(l); mt = matched(hub, sc, r["call"]); gold = qs[r["i"]]["gold"]
        out[r["i"]] = {"halluc": float(r["halluc"] or not r["parsed"]), "domain": float(r["domain_ok"]), "exact": float(r["exact_ok"]), "equiv": float(bool(mt) and any(g[x] == g[gold] for x in mt))}
    return out
R = {"greedy": {}, "paired": {}, "between_models": {}, "seeds": {}, "baselines": {}}
D = {}
for hub in HUBS:
    db, qs, sc, G = ctx(hub)
    for m in MODELS:
        for s in SETS: D[hub, m, s] = load(m, "t0_r0", hub, s)
    idx = sorted(D[hub, MODELS[0], SETS[0]]); assert all(sorted(D[hub, m, s]) == idx for m in MODELS for s in SETS)
    dom = collections.Counter(qs[i]["domain"] for i in idx); gold = collections.Counter(qs[i]["gold"] for i in idx); grp = collections.Counter(G["primary"][qs[i]["gold"]] for i in idx)
    R["baselines"][hub] = {"n": len(idx), "constant_domain": round(100 * dom.most_common(1)[0][1] / len(idx), 1), "constant_exact": round(100 * gold.most_common(1)[0][1] / len(idx), 1),
                           "constant_equiv": round(100 * grp.most_common(1)[0][1] / len(idx), 1), "top_domain": dom.most_common(1)[0][0]}
    V = lambda m, s, k: [D[hub, m, s][i][k] for i in idx]
    for m in MODELS:
        for s in SETS:
            R["greedy"][f"{hub}|{m}|{s}"] = {k: bs(V(m, s, k)) for k in MET}
        for a, b in (("dense_k1", "bm25_paper_k1"), ("bm25_paper_k1", "none_k0"), ("dense_k1", "none_k0"), ("oracle_k1", "dense_k1")):
            R["paired"][f"{hub}|{m}|{a}-{b}"] = {k: bs(np.array(V(m, a, k)) - np.array(V(m, b, k))) for k in MET}
    for s in SETS:
        for a, b in (("llama3.1-8b", "qwen2.5-coder-7b"), ("qwen3-8b", "qwen2.5-coder-7b"), ("qwen3-8b", "llama3.1-8b")):
            R["between_models"][f"{hub}|{s}|{a}-{b}"] = {k: bs(np.array(V(a, s, k)) - np.array(V(b, s, k))) for k in MET}
    for m in MODELS:
        for s in SETS:
            runs = [load(m, f"t0.7_r{r}", hub, s) for r in (1, 2, 3)]
            vals = {k: [round(100 * float(np.mean([x[i][k] for i in idx])), 1) for x in runs] for k in MET}
            R["seeds"][f"{hub}|{m}|{s}"] = {k: {"runs": v, "mean": round(float(np.mean(v)), 1), "min": min(v), "max": max(v)} for k, v in vals.items()}
            R["seeds"][f"{hub}|{m}|{s}"]["answer_identical_to_greedy"] = None
json.dump(R, open(os.path.join(RES, "step3_analysis.json"), "w"), indent=1)
f = lambda v: f"{v[0]:5.1f} [{v[1]:5.1f},{v[2]:5.1f}]"
for hub in HUBS:
    print(f"\n=== {hub}  baselines {R['baselines'][hub]}")
    for k in MET:
        print(f" {k}: greedy % [95% CI] | sampled mean (min-max over 3 seeds)")
        for m in MODELS:
            print(f"  {m:17s}", " | ".join(f"{s.split('_k')[0][:6]} {f(R['greedy'][f'{hub}|{m}|{s}'][k])} ({R['seeds'][f'{hub}|{m}|{s}'][k]['mean']:.1f}; {R['seeds'][f'{hub}|{m}|{s}'][k]['min']:.1f}-{R['seeds'][f'{hub}|{m}|{s}'][k]['max']:.1f})" for s in SETS))
    print(" paired differences (greedy), points [95% CI]")
    for pr in ("dense_k1-bm25_paper_k1", "bm25_paper_k1-none_k0", "dense_k1-none_k0"):
        for m in MODELS:
            print(f"  {pr:24s} {m:17s}", "  ".join(f"{k} {f(R['paired'][f'{hub}|{m}|{pr}'][k])}" for k in MET))
    print(" between models (greedy)")
    for s in SETS:
        for pr in ("llama3.1-8b-qwen2.5-coder-7b", "qwen3-8b-qwen2.5-coder-7b", "qwen3-8b-llama3.1-8b"):
            print(f"  {s:14s} {pr:30s}", "  ".join(f"{k} {f(R['between_models'][f'{hub}|{s}|{pr}'][k])}" for k in MET[:3]))
