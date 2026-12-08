"""Step 2: re-score stored outputs with the equivalence metric. Usage: python rescore.py <results subdir, e.g. pilot> [out name]"""
import sys, json, glob, os, re
import numpy as np
from common import *
from equiv import groups, VARIANTS
from run_llm import TorchScorer
from generic_run import GenericScorer

rng = np.random.default_rng(0)
B = 5000


def ci(x):
    x = np.asarray(x, float); n = len(x)
    bs = x[rng.integers(0, n, (B, n))].mean(1)
    return [round(float(x.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d)
    bs = d[rng.integers(0, n, (B, n))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


CTX = {}
def ctx(hub):
    if hub not in CTX:
        db, qs = load_hub(hub)
        sc = TorchScorer(db) if hub == "torchhub" else GenericScorer(db)
        G = {v: groups(db, **kw) for v, kw in VARIANTS.items()}
        CTX[hub] = (db, qs, sc, G)
    return CTX[hub]


def matched(hub, sc, call):
    if call is None: return []
    if hub == "torchhub": return sc.match(call)
    hit = ids(call) & sc.all
    return [i for i, s in enumerate(sc.ids) if s & hit]


from generic_run import ids


def rescore_file(hub, path):
    db, qs, sc, G = ctx(hub)
    out = {v: [] for v in G}; base = {"domain": [], "exact": [], "halluc": []}; order = []
    for l in open(path):
        r = json.loads(l); q = qs[r["i"]]; m = matched(hub, sc, r["call"]); order.append(r["i"])
        base["domain"].append(bool(r["domain_ok"])); base["exact"].append(bool(r["exact_ok"])); base["halluc"].append(bool(r["halluc"]))
        for v, g in G.items():
            out[v].append(bool(m) and any(g[x] == g[q["gold"]] for x in m))
    return order, base, out


if __name__ == "__main__":
    sub = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    files = sorted(glob.glob(os.path.join(RES, sub, "**", "llm_*.jsonl"), recursive=True))
    res = {}
    for p in files:
        m = re.match(r"llm_(\w+?)_(\w+?)_k(\d+)\.jsonl", os.path.basename(p)); hub = m.group(1)
        tag = os.path.basename(os.path.dirname(p)) if sub != "pilot" else "pilot"
        order, base, out = rescore_file(hub, p)
        res[f"{tag}|{hub}|{m.group(2)}_k{m.group(3)}"] = {"order": order, "base": {k: ci(v) for k, v in base.items()},
                                                            "equiv": {v: ci(x) for v, x in out.items()}, "_raw": {v: [int(z) for z in x] for v, x in out.items()}, "_raw_base": {k: [int(z) for z in v] for k, v in base.items()}}
    # sanity: handle_only vs exact, domain_only vs domain
    diff_e = [abs(np.mean(v["_raw"]["handle_only"]) - np.mean(v["_raw_base"]["exact"])) for v in res.values()]
    diff_d = [abs(np.mean(v["_raw"]["domain_only"]) - np.mean(v["_raw_base"]["domain"])) for v in res.values()]
    print("max |handle_only - exact|:", round(max(diff_e), 3), " max |domain_only - domain|:", round(max(diff_d), 3))
    for hub in HUBS:
        print(f"\n== {hub}   (domain | EQUIV primary | exact), 95% CI on primary")
        for k, v in res.items():
            t, h, c = k.split("|")
            if h != hub: continue
            print(f"  {c:16s} dom {v['base']['domain'][0]*100:5.1f} | equiv {v['equiv']['primary'][0]*100:5.1f} [{v['equiv']['primary'][1]*100:4.1f},{v['equiv']['primary'][2]*100:4.1f}] | exact {v['base']['exact'][0]*100:5.1f}   (no-dataset {v['equiv']['no_dataset'][0]*100:4.1f} | ident-words {v['equiv']['identical_words'][0]*100:4.1f})")
    # paired contrasts under the equivalence metric
    print("\nPaired contrasts, equiv primary (a - b):")
    for hub, pairs in {"torchhub": [("dense_k1", "bm25_paper_k1"), ("dense_k1", "none_k0"), ("bm25_paper_k1", "none_k0"), ("dense_k3", "dense_k1"), ("hybrid_rrf_k1", "dense_k1")],
                       "tensorflowhub": [("dense_k1", "bm25_paper_k1"), ("dense_k1", "none_k0")], "huggingface": [("dense_k1", "bm25_paper_k1"), ("dense_k1", "none_k0")]}.items():
        for a, b in pairs:
            ka, kb = f"pilot|{hub}|{a}", f"pilot|{hub}|{b}"
            ia = {i: j for j, i in enumerate(res[ka]["order"])}; ib = {i: j for j, i in enumerate(res[kb]["order"])}
            idx = sorted(set(ia) & set(ib))
            d = paired([res[ka]["_raw"]["primary"][ia[i]] for i in idx], [res[kb]["_raw"]["primary"][ib[i]] for i in idx])
            print(f"  {hub:14s} {a} - {b}: {d[0]*100:+.1f} [{d[1]*100:+.1f}, {d[2]*100:+.1f}]")
    slim = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in res.items()}
    json.dump(slim, open(os.path.join(RES, f"step2_rescore_{sub}.json"), "w"), indent=1)
