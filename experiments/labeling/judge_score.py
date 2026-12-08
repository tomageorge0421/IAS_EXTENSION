"""Amendment 1 scoring: LLM-judged validity of Step 3 greedy answers (ANALYSIS_PLAN.md section 7).
Usage: python labeling/judge_score.py   -> writes results/step3_judged_validity.json"""
import json, os, random, collections
H = os.path.dirname(os.path.abspath(__file__)); J = os.path.join(H, "judge")
K = json.load(open(os.path.join(J, "private", "key.json"))); p2id, cells = K["pair_to_id"], K["cells"]
def load(n): return {json.loads(l)["id"]: int(json.loads(l)["score"]) for l in open(os.path.join(J, f"labels_{n}.jsonl")) if l.strip()}
A, B = load("A"), load("B"); ids = sorted(p2id.values())
assert set(A) == set(ids) and set(B) == set(ids), (len(A), len(B), len(ids))
HUBS = ["torchhub", "tensorflowhub", "huggingface"]; MODELS = ["qwen2.5-coder-7b", "llama3.1-8b", "qwen3-8b"]; SETTINGS = ["none_k0", "bm25_paper_k1", "dense_k1"]
PAIRS = [("dense_k1", "bm25_paper_k1"), ("bm25_paper_k1", "none_k0"), ("dense_k1", "none_k0")]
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


out = {"n_labelled_pairs": len(ids), "score_counts": {"A": dict(collections.Counter(A.values())), "B": dict(collections.Counter(B.values()))}}
a3 = [A[i] for i in ids]; b3 = [B[i] for i in ids]
out["agreement"] = {"kappa_3level": kappa(a3, b3), "kappa_ge1": kappa([s >= 1 for s in a3], [s >= 1 for s in b3]), "kappa_eq2": kappa([s == 2 for s in a3], [s == 2 for s in b3]),
                    "raw_ge1": round(sum((x >= 1) == (y >= 1) for x, y in zip(a3, b3)) / len(ids), 3)}
qs = {h: sorted({int(k.split("|")[3]) for k in cells if k.startswith(h + "|")}) for h in HUBS}
rng = random.Random(0)
for rule in RULES:
    R = out[rule] = {"rates": {}, "paired_diffs": {}, "pooled_over_hubs": {}, "composition": {}}
    for m in MODELS:
        pooled = {s: [] for s in SETTINGS}
        for h in HUBS:
            v = {s: [valid(cells[f"{h}|{m}|{s}|{i}"], rule) for i in qs[h]] for s in SETTINGS}
            for s in SETTINGS:
                R["rates"][f"{h}|{m}|{s}"] = ci(v[s], rng); pooled[s] += v[s]
                c = collections.Counter("halluc" if cells[f"{h}|{m}|{s}|{i}"] == "halluc" else "exact" if cells[f"{h}|{m}|{s}|{i}"] == "exact" else
                                        ("other_valid" if valid(cells[f"{h}|{m}|{s}|{i}"], rule) else "other_invalid") for i in qs[h])
                R["composition"][f"{h}|{m}|{s}"] = dict(c)
            for x, y in PAIRS: R["paired_diffs"][f"{h}|{m}|{x}-{y}"] = ci([a - b for a, b in zip(v[x], v[y])], rng)
        for s in SETTINGS: R["pooled_over_hubs"][f"{m}|{s}"] = ci(pooled[s], rng)
        for x, y in PAIRS: R["pooled_over_hubs"][f"{m}|{x}-{y}"] = ci([a - b for a, b in zip(pooled[x], pooled[y])], rng)
dst = os.path.join(H, "..", "results", "step3_judged_validity.json"); json.dump(out, open(dst, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_labelled_pairs", "score_counts", "agreement")}))
for h in HUBS:
    print("\n" + h + "  judged valid % [95% CI], rule both_ge1")
    for m in MODELS: print(f"  {m:18s}", "  ".join(f"{s}: {out['both_ge1']['rates'][f'{h}|{m}|{s}']}" for s in SETTINGS))
    for m in MODELS: print(f"  {m:18s}", "  ".join(f"{x.split('_')[0]}-{y.split('_')[0]}: {out['both_ge1']['paired_diffs'][f'{h}|{m}|{x}-{y}']}" for x, y in PAIRS))
