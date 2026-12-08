"""Bootstrap 95% CIs (resampling questions) and paired differences for all experiments. Writes results/summary_ci.json and prints tables."""
import json, os, glob, collections
import numpy as np
from common import RES as _R
import sys
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_R, "pilot")

rng = np.random.default_rng(0)
B = 5000


def load(path):
    return [json.loads(l) for l in open(path)]


def ci(x):
    x = np.asarray(x, float); n = len(x)
    bs = x[rng.integers(0, n, (B, n))].mean(1)
    return [round(float(x.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def paired(a, b):
    """mean(a-b) with CI, a and b aligned per question."""
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d)
    bs = d[rng.integers(0, n, (B, n))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


out = {}
# ---- B: Torch Hub end-to-end
cfgs = ["none_k0", "bm25_paper_k1", "dense_k1", "hybrid_rrf_k1", "dense_k3", "hybrid_rrf_k3", "bm25_paper_k3", "oracle_k1"]
rows = {c: {r["i"]: r for r in load(f"{RES}/llm_torchhub_{c}.jsonl")} for c in cfgs}
out["B_torchhub"] = {c: {m: ci([r[m] for r in rows[c].values()]) for m in ("domain_ok", "exact_ok", "halluc")} for c in cfgs}
pairs = [("dense_k1", "bm25_paper_k1"), ("dense_k1", "none_k0"), ("bm25_paper_k1", "none_k0"), ("hybrid_rrf_k1", "dense_k1"), ("dense_k3", "dense_k1"), ("dense_k1", "oracle_k1")]
out["B_torchhub_paired"] = {}
for a, b in pairs:
    idx = sorted(set(rows[a]) & set(rows[b]))
    out["B_torchhub_paired"][f"{a} - {b}"] = {m: paired([rows[a][i][m] for i in idx], [rows[b][i][m] for i in idx]) for m in ("domain_ok", "exact_ok", "halluc")}
# ---- B: other hubs
for hub in ("tensorflowhub", "huggingface"):
    fs = {os.path.basename(p)[len(f"llm_{hub}_"):-6]: p for p in glob.glob(f"{RES}/llm_{hub}_*.jsonl")}
    if not fs:
        continue
    rr = {c: {r["i"]: r for r in load(p)} for c, p in fs.items()}
    out[f"B_{hub}"] = {c: {m: ci([r[m] for r in rr[c].values()]) for m in ("domain_ok", "exact_ok", "halluc")} | {"n": len(rr[c])} for c in sorted(rr)}
    out[f"B_{hub}_paired"] = {}
    for a, b in [("dense_k1", "bm25_paper_k1"), ("dense_k1", "none_k0"), ("bm25_paper_k1", "none_k0")]:
        if a in rr and b in rr:
            idx = sorted(set(rr[a]) & set(rr[b]))
            out[f"B_{hub}_paired"][f"{a} - {b}"] = {m: paired([rr[a][i][m] for i in idx], [rr[b][i][m] for i in idx]) for m in ("domain_ok", "exact_ok", "halluc")}
# ---- C
cm = {m: load(f"{RES}/constraint_{m}.jsonl") for m in ("plain", "retr", "prefilter", "oracle_f")}
out["C"] = {m: {"valid": ci([r["valid"] for r in v]), "n": len(v)} for m, v in cm.items()}
out["C_paired"] = {"prefilter - plain": {"valid": paired([r["valid"] for r in cm["prefilter"]], [r["valid"] for r in cm["plain"]])}}
# ---- A
out["A"] = {}
for k in ("control", "rename", "move", "swap", "rename_hint"):
    r = load(f"{RES}/drift_{k}.jsonl"); out["A"][k] = {"follow": ci([x["outcome"] == "follow" for x in r]), "stale": ci([x["outcome"] == "stale" for x in r]), "n": len(r)}
out["A2_conflict"] = {}
for p in sorted(glob.glob(f"{RES}/conflict_*.jsonl")):
    r = load(p); name = os.path.basename(p)[9:-6]
    out["A2_conflict"][name] = {"follow_new": ci([x["outcome"] == "follow" for x in r]), "stale": ci([x["outcome"] == "stale" for x in r]), "other": ci([x["outcome"] not in ("follow", "stale") for x in r]), "n": len(r)}
json.dump(out, open(f"{RES}/summary_ci.json", "w"), indent=1)
for sec, v in out.items():
    print("==", sec)
    for k, x in v.items():
        print("  ", k, json.dumps(x))
