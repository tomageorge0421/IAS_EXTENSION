"""Step 7 (P5) analysis (ANALYSIS_PLAN.md section 10). Usage: python p5_analysis.py [slice|full]
slice: early check on the first 100 questions of each test set (settings none, dense), prints the stop-rule verdict.
full: all comparisons, writes results/p5_analysis.json. Tolerates missing files."""
import json, os, sys, numpy as np
from common import RES
mode = sys.argv[1] if len(sys.argv) > 1 else "full"
rng = np.random.default_rng(0); B = 5000
TAGS = {"base": "p5-base", "V0": "p5-v0", "V1": "p5-v1", "V2": "p5-v2"}
HUBS = ["torchhub", "tensorflowhub", "huggingface"]; SET = {"none": "none_k0", "bm25": "bm25_paper_k1", "dense": "dense_k1", "oracle": "oracle_k1"}
MET = {"halluc": "halluc", "domain": "domain_ok", "exact": "exact_ok"}


def bs(x):
    x = np.asarray(x, float); n = len(x); b = x[rng.integers(0, n, (B, n))].mean(1)
    return [round(100 * float(x.mean()), 1), round(100 * float(np.percentile(b, 2.5)), 1), round(100 * float(np.percentile(b, 97.5)), 1), n]


def rows(tag, hub, s, limit=None):
    p = os.path.join(RES, "p5", f"{TAGS[tag]}_t0_r0", f"llm_{hub}_{SET[s][:-3] if s != 'none' else 'none'}_k{0 if s == 'none' else 1}.jsonl")
    if not os.path.exists(p): return None
    r = [json.loads(l) for l in open(p)]
    return r[:limit] if limit else r


def vec(r, m): return {x["i"]: float(x[MET[m]]) for x in r}
def diff(a, b): return {i: a[i] - b[i] for i in a if i in b}


R = {"rates": {}, "diff": {}, "pooled": {}, "clear": {}, "conflict": {}, "conflict_diff": {}}
lim = 100 if mode == "slice" else None
sets = ["none", "dense"] if mode == "slice" else list(SET)
for t in TAGS:
    for h in HUBS:
        for s in sets:
            r = rows(t, h, s, lim)
            if r:
                for m in MET: R["rates"][f"{t}|{h}|{s}|{m}"] = bs(list(vec(r, m).values()))
CMP = [(t, "base", s) for t in ("V0", "V1", "V2") for s in sets] + ([("V2", "V1", s) for s in ("bm25", "dense")] + [("V1", "V2", "oracle")] if mode == "full" else [])
for a, b, s in CMP:
    for m in MET:
        per, allq = {}, []
        for h in HUBS:
            ra, rb = rows(a, h, s, lim), rows(b, h, s, lim)
            if ra and rb:
                d = diff(vec(ra, m), vec(rb, m)); per[h] = d; allq += list(d.values())
                R["diff"][f"{a}-{b}|{h}|{s}|{m}"] = bs(list(d.values()))
        if per: R["pooled"][f"{a}-{b}|{s}|{m}"] = bs(allq)
        sign = [1 if v[1] > 0 else -1 if v[2] < 0 else 0 for k, v in R["diff"].items() if k.startswith(f"{a}-{b}|") and k.endswith(f"|{s}|{m}")]
        R["clear"][f"{a}-{b}|{s}|{m}"] = {"hubs_positive": sign.count(1), "hubs_negative": sign.count(-1), "clear": sign.count(1) >= 2 or sign.count(-1) >= 2}
if mode == "full":
    def cf(tag, h, k, o):
        p = os.path.join(RES, "p5", f"{TAGS[tag]}_t0_r0", f"s5_conflict_{h}_{k}_d1_{o}_none.jsonl")
        return {json.loads(l)["i"]: float(json.loads(l)["outcome"] == "follow") for l in open(p)} if os.path.exists(p) else None
    for t in TAGS:
        for h in HUBS:
            for o in ("new_first", "stale_first"):
                v = [cf(t, h, k, o) for k in ("rename", "move")]
                if all(v): R["conflict"][f"{t}|{h}|{o}"] = bs([(v[0][i] + v[1][i]) / 2 for i in v[0]])
    for t in ("V0", "V1", "V2"):
        for h in HUBS:
            for o in ("new_first", "stale_first"):
                a, b = [cf(t, h, k, o) for k in ("rename", "move")], [cf("base", h, k, o) for k in ("rename", "move")]
                if all(a) and all(b): R["conflict_diff"][f"{t}-base|{h}|{o}"] = bs([((a[0][i] + a[1][i]) - (b[0][i] + b[1][i])) / 2 for i in a[0]])
out = os.path.join(RES, "p5_analysis_slice.json" if mode == "slice" else "p5_analysis.json"); json.dump(R, open(out, "w"), indent=1)
f = lambda v: "  n/a  " if not v else f"{v[0]:5.1f}[{v[1]:5.1f},{v[2]:5.1f}]"
print(f"mode {mode}")
for h in HUBS + ["pooled"]:
    for s in sets:
        print(f"{h:14s} {s:6s}", "  ".join(f"{t}: h {f(R['rates'].get(f'{t}|{h}|{s}|halluc')) if h!='pooled' else '':>20s}" for t in TAGS) if h != "pooled" else "")
print("-- pooled differences vs base (points)")
for a, b, s in CMP:
    print(f"{a}-{b} {s:6s}", "  ".join(f"{m}: {f(R['pooled'].get(f'{a}-{b}|{s}|{m}'))}" for m in MET))
if mode == "slice":
    ok = False
    for t in ("V0", "V1", "V2"):
        for s in ("none", "dense"):
            h = R["pooled"].get(f"{t}-base|{s}|halluc"); d = R["pooled"].get(f"{t}-base|{s}|domain")
            if (h and h[0] <= -5) or (d and d[0] >= 5): ok = True
    print("STOP-RULE VERDICT:", "signal present (continue)" if ok else "NO SIGNAL so far (report to user)")
