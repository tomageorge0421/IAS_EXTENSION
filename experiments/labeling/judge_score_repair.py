"""Step 4: LLM-judged validity before vs after cand_q repair (same 50 questions per hub as Step 3a).
Usage: python labeling/judge_score_repair.py -> results/step4_judged_validity.json"""
import json, os, random, collections
H = os.path.dirname(os.path.abspath(__file__)); J = os.path.join(H, "judge")
K0 = json.load(open(os.path.join(J, "private", "key.json"))); K1 = json.load(open(os.path.join(J, "private", "key_repair.json")))
p2id, before, after, new_ids = K1["pair_to_id"], K0["cells"], K1["cells"], K1["new_ids"]
def load(n):
    d = {}
    for f in (f"labels_{n}.jsonl", f"labels_{n}_repair.jsonl"):
        for l in open(os.path.join(J, f)):
            if l.strip(): x = json.loads(l); assert x["id"] not in d and int(x["score"]) in (0, 1, 2); d[x["id"]] = int(x["score"])
    return d
A, B = load("A"), load("B")
assert set(A) == set(B) == set(p2id.values()), (len(A), len(B), len(p2id))
HUBS = ["torchhub", "tensorflowhub", "huggingface"]; MODELS = ["qwen2.5-coder-7b", "llama3.1-8b", "qwen3-8b"]; SETTINGS = ["none_k0", "bm25_paper_k1", "dense_k1"]
RULES = {"both_ge1": lambda a, b: a >= 1 and b >= 1, "either_ge1": lambda a, b: a >= 1 or b >= 1, "both_eq2": lambda a, b: a == 2 and b == 2}
def kappa(x, y):
    n = len(x); po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in set(x) | set(y))
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0
def valid(v, rule):
    if v == "halluc": return 0
    if v == "exact": return 1
    j = p2id[v]; return int(RULES[rule](A[j], B[j]))
def ci(vals, rng):
    n = len(vals); bs = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(5000))
    return [round(100 * sum(vals) / n, 1), round(100 * bs[124], 1), round(100 * bs[4874], 1)]
a3 = [A[i] for i in new_ids]; b3 = [B[i] for i in new_ids]
out = {"arm": K1["arm"], "n_new_pairs": len(new_ids), "new_score_counts": {"A": dict(collections.Counter(a3)), "B": dict(collections.Counter(b3))},
       "new_agreement": {"kappa_3level": kappa(a3, b3), "kappa_ge1": kappa([s >= 1 for s in a3], [s >= 1 for s in b3]), "raw_ge1": round(sum((x >= 1) == (y >= 1) for x, y in zip(a3, b3)) / len(new_ids), 3)}}
qs = {h: sorted({int(k.split("|")[3]) for k in before if k.startswith(h + "|")}) for h in HUBS}
rng = random.Random(0)
for rule in RULES:
    R = out[rule] = {"rates": {}, "pooled_over_hubs": {}, "fate_of_repaired": {}, "none_repaired_vs_dense": {}}
    for m in MODELS:
        pb = {s: [] for s in SETTINGS}; pa = {s: [] for s in SETTINGS}
        for h in HUBS:
            for s in SETTINGS:
                ks = [f"{h}|{m}|{s}|{i}" for i in qs[h]]
                vb = [valid(before[k], rule) for k in ks]; va = [valid(after[k], rule) for k in ks]
                R["rates"][f"{h}|{m}|{s}"] = {"before": ci(vb, rng), "after": ci(va, rng), "after-before": ci([x - y for x, y in zip(va, vb)], rng)}
                pb[s] += vb; pa[s] += va
                rep = [k for k in ks if before[k] == "halluc"]
                R["fate_of_repaired"][f"{h}|{m}|{s}"] = dict(collections.Counter("halluc" if after[k] == "halluc" else "exact" if after[k] == "exact" else
                                                           ("other_valid" if valid(after[k], rule) else "other_invalid") for k in rep))
            x = [valid(after[f"{h}|{m}|none_k0|{i}"], rule) for i in qs[h]]; y = [valid(before[f"{h}|{m}|dense_k1|{i}"], rule) for i in qs[h]]
            R["none_repaired_vs_dense"][f"{h}|{m}"] = ci([a - b for a, b in zip(x, y)], rng)
        for s in SETTINGS:
            R["pooled_over_hubs"][f"{m}|{s}"] = {"before": ci(pb[s], rng), "after": ci(pa[s], rng), "after-before": ci([x - y for x, y in zip(pa[s], pb[s])], rng)}
        R["pooled_over_hubs"][f"{m}|none_repaired-dense"] = ci([a - b for a, b in zip(pa["none_k0"], pb["dense_k1"])], rng)
        R["pooled_over_hubs"][f"{m}|dense_repaired-none_repaired"] = ci([a - b for a, b in zip(pa["dense_k1"], pa["none_k0"])], rng)
json.dump(out, open(os.path.join(H, "..", "results", "step4_judged_validity.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_new_pairs", "new_score_counts", "new_agreement")}))
R = out["both_ge1"]
for h in HUBS:
    print("\n" + h + "  judged valid % before -> after  (after-before [95% CI]), rule both_ge1")
    for m in MODELS: print(f"  {m:18s}", "  ".join(f"{s.split('_')[0]}: {R['rates'][f'{h}|{m}|{s}']['before'][0]}->{R['rates'][f'{h}|{m}|{s}']['after'][0]} {R['rates'][f'{h}|{m}|{s}']['after-before']}" for s in SETTINGS), "| none+repair - dense:", R["none_repaired_vs_dense"][f"{h}|{m}"])
print("\npooled")
for m in MODELS: print(f"  {m:18s}", "  ".join(f"{s.split('_')[0]}: {R['pooled_over_hubs'][f'{m}|{s}']['before'][0]}->{R['pooled_over_hubs'][f'{m}|{s}']['after'][0]} {R['pooled_over_hubs'][f'{m}|{s}']['after-before']}" for s in SETTINGS), "| none+repair - dense:", R["pooled_over_hubs"][f"{m}|none_repaired-dense"], "| dense+repair - none+repair:", R["pooled_over_hubs"][f"{m}|dense_repaired-none_repaired"])
