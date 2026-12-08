"""Step 4 analysis (ANALYSIS_PLAN.md section 8). Writes results/step4_analysis.json and prints the main tables."""
import json, os, collections
import numpy as np
from common import *
rng = np.random.default_rng(0); B = 5000
MODELS = ["qwen2.5-coder-7b", "llama3.1-8b", "qwen3-8b"]; SETS = ["none_k0", "bm25_paper_k1", "dense_k1"]; ARMS = ["cand_q", "retry", "cand_c"]; MET = ["halluc", "domain", "exact"]
def bs(x):
    x = np.asarray(x, float); n = len(x); b = x[rng.integers(0, n, (B, n))].mean(1)
    return [round(100 * float(x.mean()), 1), round(100 * float(np.percentile(b, 2.5)), 1), round(100 * float(np.percentile(b, 97.5)), 1)]
m3 = lambda r: {"halluc": float(r["halluc"] or not r["parsed"]), "domain": float(r["domain_ok"]), "exact": float(r["exact_ok"])}
def rows(m, f): return {json.loads(l)["i"]: json.loads(l) for l in open(os.path.join(RES, "main", f"{m}_t0_r0", f))}
R = {"before_after": {}, "arm_diffs": {}, "fate": {}, "none_repair_vs_dense": {}, "cost": {}, "gold_in_cands": {}, "changed_answer": {}}
for hub in HUBS:
    for m in MODELS:
        base = {s: rows(m, f"llm_{hub}_{s}.jsonl") for s in SETS}; idx = sorted(base["none_k0"]); fin = {}
        for s in SETS:
            fl = [i for i in idx if base[s][i]["halluc"] or not base[s][i]["parsed"]]
            for a in ARMS:
                rep = rows(m, f"repair_{a}_{hub}_{s}.jsonl"); assert sorted(rep) == fl, (hub, m, s, a, len(rep), len(fl))
                fin[s, a] = {i: m3(rep.get(i, base[s][i])) for i in idx}; k = f"{hub}|{m}|{s}|{a}"
                R["before_after"][k] = {x: {"before": bs([m3(base[s][i])[x] for i in idx]), "after": bs([fin[s, a][i][x] for i in idx]),
                                            "diff": bs([fin[s, a][i][x] - m3(base[s][i])[x] for i in idx])} for x in MET}
                c = collections.Counter("still_halluc" if (r["halluc"] or not r["parsed"]) else "exact" if r["exact_ok"] else "right_domain" if r["domain_ok"] else "wrong_domain" for r in rep.values())
                R["fate"][k] = {"flagged": len(fl), **dict(c)}
                R["cost"][k] = round(len(fl) / len(idx), 3)
                R["changed_answer"][k] = sum((r["call"] or "") != (r["call_before"] or "") for r in rep.values())
                if a != "retry": R["gold_in_cands"][k] = [sum(r["gold_in_cands"] for r in rep.values()), sum(r["gold_in_cands"] and r["exact_ok"] for r in rep.values())]
            for a, b in (("cand_q", "retry"), ("cand_q", "cand_c"), ("cand_c", "retry")):
                R["arm_diffs"][f"{hub}|{m}|{s}|{a}-{b}"] = {x: bs([fin[s, a][i][x] - fin[s, b][i][x] for i in idx]) for x in MET}
        R["none_repair_vs_dense"][f"{hub}|{m}"] = {x: bs([fin["none_k0", "cand_q"][i][x] - m3(base["dense_k1"][i])[x] for i in idx]) for x in MET}
        R["none_repair_vs_dense"][f"{hub}|{m}|dense_repaired"] = {x: bs([fin["none_k0", "cand_q"][i][x] - fin["dense_k1", "cand_q"][i][x] for i in idx]) for x in MET}
json.dump(R, open(os.path.join(RES, "step4_analysis.json"), "w"), indent=1)
f = lambda v: f"{v[0]:5.1f} [{v[1]:5.1f},{v[2]:5.1f}]"
for hub in HUBS:
    print(f"\n=== {hub}")
    for a in ARMS:
        print(f" arm {a}: after (after-before [CI]) halluc | domain | exact ; fate")
        for m in MODELS:
            for s in SETS:
                k = f"{hub}|{m}|{s}|{a}"; ba = R["before_after"][k]
                print(f"  {m:17s} {s:14s}", " | ".join(f"{ba[x]['before'][0]:5.1f}->{ba[x]['after'][0]:5.1f} ({f(ba[x]['diff'])})" for x in MET), R["fate"][k], "changed", R["changed_answer"][k], "goldInCands/thenExact", R["gold_in_cands"].get(k))
    print(" arm differences after repair (points)")
    for pr in ("cand_q-retry", "cand_q-cand_c", "cand_c-retry"):
        for m in MODELS:
            for s in SETS: print(f"  {pr:14s} {m:17s} {s:14s}", "  ".join(f"{x} {f(R['arm_diffs'][f'{hub}|{m}|{s}|{pr}'][x])}" for x in MET))
    print(" none+cand_q repair minus dense top-1 (unrepaired) || minus dense+repair")
    for m in MODELS: print(f"  {m:17s}", "  ".join(f"{x} {f(R['none_repair_vs_dense'][f'{hub}|{m}'][x])}" for x in MET), "||", "  ".join(f"{x} {f(R['none_repair_vs_dense'][f'{hub}|{m}|dense_repaired'][x])}" for x in MET))
