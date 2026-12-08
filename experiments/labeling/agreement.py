"""Step 2b: annotator agreement and metric validation, following ANALYSIS_PLAN.md sections 2-3."""
import json, os, collections
H = os.path.dirname(os.path.abspath(__file__))
key = json.load(open(f"{H}/private/key.json"))
def load(n): return {json.loads(l)["id"]: json.loads(l) for l in open(f"{H}/labels_{n}.jsonl") if l.strip()}
A, B = load("A"), load("B")
ids = sorted(key)
assert set(A) == set(ids) and set(B) == set(ids), (len(A), len(B), len(ids))


def kappa(x, y):
    n = len(x); po = sum(a == b for a, b in zip(x, y)) / n
    cats = set(x) | set(y); pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


out = {}
a3 = [A[i]["score"] for i in ids]; b3 = [B[i]["score"] for i in ids]
out["n_items"] = len(ids)
out["score_counts"] = {"A": dict(collections.Counter(a3)), "B": dict(collections.Counter(b3))}
out["kappa_3level"] = kappa(a3, b3)
for name, thr in (("valid_ge1", 1), ("valid_eq2", 2)):
    a = [s >= thr for s in a3]; b = [s >= thr for s in b3]
    res = {"kappa_AB": kappa(a, b), "raw_agreement": round(sum(x == y for x, y in zip(a, b)) / len(a), 3)}
    ctrl = [i for i in ids if key[i]["control"]]
    res["controls_valid"] = {"A": sum(A[i]["score"] >= thr for i in ctrl), "B": sum(B[i]["score"] >= thr for i in ctrl), "n": len(ctrl)}
    ref = [i for i in ids if not key[i]["control"] and (A[i]["score"] >= thr) == (B[i]["score"] >= thr)]
    y = [A[i]["score"] >= thr for i in ref]
    res["reference_n"] = len(ref); res["reference_valid_rate"] = round(sum(y) / len(y), 3)
    res["metrics"] = {}
    for m in ("domain", "primary", "no_dataset", "identical_words", "exact"):
        p = [key[i][m] if m != "exact" else key[i]["exact"] for i in ref]
        tp = sum(a and b for a, b in zip(p, y)); fp = sum(a and not b for a, b in zip(p, y)); fn = sum((not a) and b for a, b in zip(p, y))
        res["metrics"][m] = {"kappa": kappa(p, y), "agreement": round(sum(a == b for a, b in zip(p, y)) / len(y), 3), "says_correct": round(sum(p) / len(p), 3),
                             "precision": round(tp / (tp + fp), 3) if tp + fp else None, "recall": round(tp / (tp + fn), 3) if tp + fn else None}
    res["by_hub"] = {}
    for hub in ("torchhub", "tensorflowhub", "huggingface"):
        r = [i for i in ref if key[i]["hub"] == hub]; yy = [A[i]["score"] >= thr for i in r]
        res["by_hub"][hub] = {"n": len(r), "valid_rate": round(sum(yy) / len(yy), 3) if r else None,
                              **{m: round(sum(key[i][m] == v for i, v in zip(r, yy)) / len(r), 3) for m in ("domain", "primary", "no_dataset")}}
    res["by_setting_valid_rate"] = {}
    for hub in ("torchhub", "tensorflowhub", "huggingface"):
        for s in ("none_k0", "bm25_paper_k1", "dense_k1"):
            r = [i for i in ref if key[i]["hub"] == hub and key[i]["setting"] == s]
            res["by_setting_valid_rate"][f"{hub}|{s}"] = [sum(A[i]["score"] >= thr for i in r), len(r)]
    out[name] = res
json.dump(out, open(f"{H}/agreement.json", "w"), indent=1)
print(json.dumps(out, indent=1))
