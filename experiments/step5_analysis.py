"""Step 5 analysis (ANALYSIS_PLAN.md section 9). Writes results/step5_analysis.json and prints the main tables.
Tolerates missing cells (partial runs), so it can be tested while the queue is running; only a complete run is interpreted."""
import json, os, random, collections
import numpy as np
from common import *
rng = np.random.default_rng(0); B = 5000
MODELS = ["qwen2.5-coder-7b", "llama3.1-8b", "qwen3-8b"]
SINGLE = {"torchhub": ["control", "rename", "move", "swap", "rename_hint"], "tensorflowhub": ["control", "rename", "move", "version", "rename_hint"], "huggingface": ["control", "rename", "move", "rename_hint"]}
KINDS = ["rename", "move"]


def bs(x):
    x = np.asarray(x, float); n = len(x); b = x[rng.integers(0, n, (B, n))].mean(1)
    return [round(100 * float(x.mean()), 1), round(100 * float(np.percentile(b, 2.5)), 1), round(100 * float(np.percentile(b, 97.5)), 1), n]


def load(m, name):
    p = os.path.join(RES, "main", f"{m}_t0_r0", name)
    return {json.loads(l)["i"]: json.loads(l)["outcome"] for l in open(p)} if os.path.exists(p) else None


def fol(cell, share="follow"):
    return {i: float(o == share) for i, o in cell.items()}


def paired(a, b):
    """dict question -> value difference (a - b) on the common questions."""
    return {i: a[i] - b[i] for i in a if i in b}


def avg(dicts):
    """per-question mean over several dicts (common questions only)."""
    ds = [d for d in dicts if d is not None]
    if len(ds) != len(dicts) or not ds:
        return None
    ks = set(ds[0]).intersection(*[set(d) for d in ds[1:]])
    return {i: sum(d[i] for d in ds) / len(ds) for i in ks}


def ci(d):
    return bs(list(d.values())) if d else None


R = {"conflict_avg": {}, "single": {}, "single_vs_control": {}, "hint_effect": {}, "conflict": {}, "contrasts": {}, "contrasts_by_kind": {}, "shuffled": {}, "completeness": {}}
for hub in HUBS:
    for m in MODELS:
        S = {mut: load(m, f"s5_single_{hub}_{mut}.jsonl") for mut in SINGLE[hub]}
        for mut, c in S.items():
            if c:
                R["single"][f"{hub}|{m}|{mut}"] = {"follow": bs(list(fol(c).values())), "stale": bs(list(fol(c, "stale").values())), "other": bs(list(fol(c, "mixed_or_other").values())), "format_fail": bs(list(fol(c, "format_fail").values()))}
        for mut in SINGLE[hub][1:]:
            if S["control"] and S[mut]:
                R["single_vs_control"][f"{hub}|{m}|{mut}"] = ci(paired(fol(S[mut]), fol(S["control"])))
        if S["rename"] and S["rename_hint"]:
            R["hint_effect"][f"{hub}|{m}"] = ci(paired(fol(S["rename_hint"]), fol(S["rename"])))
        C = {}
        for k in KINDS:
            for d in (0, 1):
                for o in ("new_first", "stale_first"):
                    C[k, d, o, "none"] = load(m, f"s5_conflict_{hub}_{k}_d{d}_{o}_none.jsonl")
            for o in ("new_first", "stale_first"):
                C[k, 1, o, "instruction"] = load(m, f"s5_conflict_{hub}_{k}_d1_{o}_instruction.jsonl")
            C[k, 1, "na", "keep_newest"] = load(m, f"s5_conflict_{hub}_{k}_d1_na_keep_newest.jsonl")
        R["completeness"][f"{hub}|{m}"] = {"single_cells": sum(v is not None for v in S.values()), "conflict_cells": sum(v is not None for v in C.values())}
        for (k, d, o, s), c in C.items():
            if c:
                R["conflict"][f"{hub}|{m}|{k}|d{d}|{o}|{s}"] = {"follow": bs(list(fol(c).values())), "stale": bs(list(fol(c, "stale").values())), "other": bs(list(fol(c, "mixed_or_other").values()))}
        for (d, o, st) in [(0, "new_first", "none"), (0, "stale_first", "none"), (1, "new_first", "none"), (1, "stale_first", "none"), (1, "new_first", "instruction"), (1, "stale_first", "instruction"), (1, "na", "keep_newest")]:
            a = avg([fol(C[k, d, o, st]) if C.get((k, d, o, st)) else None for k in KINDS])
            if a:
                R["conflict_avg"][f"{hub}|{m}|d{d}|{o}|{st}"] = ci(a)
        F = lambda key: (fol(C[key]) if C.get(key) else None)
        def both(fn):  # contrast per kind and averaged over kinds
            per = {k: fn(k) for k in KINDS}
            return per, avg([per[k] for k in KINDS])
        def sub(a, b):
            return None if a is None or b is None else paired(a, b)
        contrasts = {}
        for d in (0, 1):
            contrasts[f"position_d{d}"] = both(lambda k: sub(F((k, d, "stale_first", "none")), F((k, d, "new_first", "none"))))  # new document last minus first
        for o in ("new_first", "stale_first"):
            contrasts[f"dates_{o}"] = both(lambda k: sub(F((k, 1, o, "none")), F((k, 0, o, "none"))))
            contrasts[f"instruction_{o}"] = both(lambda k: sub(F((k, 1, o, "instruction")), F((k, 1, o, "none"))))
            contrasts[f"keep_newest_vs_none_{o}"] = both(lambda k: sub(F((k, 1, "na", "keep_newest")), F((k, 1, o, "none"))))
        for name, (per, av) in contrasts.items():
            R["contrasts"][f"{hub}|{m}|{name}"] = ci(av)
            for k in KINDS:
                R["contrasts_by_kind"][f"{hub}|{m}|{name}|{k}"] = ci(per[k])
        # shuffled order: per question a coin (seed 7) picks the answer of one of the two fixed orders
        for d in (0, 1):
            per = {}
            for k in KINDS:
                a, b = F((k, d, "new_first", "none")), F((k, d, "stale_first", "none"))
                if a and b:
                    r7 = random.Random(7); per[k] = {i: (a[i] if r7.random() < 0.5 else b[i]) for i in sorted(set(a) & set(b))}
            if len(per) == 2:
                R["shuffled"][f"{hub}|{m}|d{d}"] = {"avg_kinds": ci(avg(list(per.values()))), **{k: ci(v) for k, v in per.items()}}
# clear counts: CI excludes 0 with the same sign for >= 2 of 3 models
R["clear"] = {}
for hub in HUBS:
    names = sorted({k.split("|")[2] for k in R["contrasts"] if k.startswith(hub + "|")})
    for n in names:
        v = [R["contrasts"].get(f"{hub}|{m}|{n}") for m in MODELS]
        pos = sum(1 for x in v if x and x[1] > 0); neg = sum(1 for x in v if x and x[2] < 0)
        R["clear"][f"{hub}|{n}"] = {"models_positive": pos, "models_negative": neg, "clear": bool(pos >= 2 or neg >= 2), "available": sum(x is not None for x in v)}
json.dump(R, open(os.path.join(RES, "step5_analysis.json"), "w"), indent=1)
f = lambda v: "   n/a   " if not v else f"{v[0]:5.1f}[{v[1]:5.1f},{v[2]:5.1f}]"
print("completeness", {k: v for k, v in R["completeness"].items()})
for hub in HUBS:
    print(f"\n=== {hub}: single changed document, follow-new % [95% CI]")
    for m in MODELS:
        print(f"  {m:17s}", "  ".join(f"{mut}:{f(R['single'].get(f'{hub}|{m}|{mut}', {}).get('follow'))}" for mut in SINGLE[hub]))
    print("  difference to control / hint effect (points)")
    for m in MODELS:
        print(f"  {m:17s}", "  ".join(f"{mut}:{f(R['single_vs_control'].get(f'{hub}|{m}|{mut}'))}" for mut in SINGLE[hub][1:]), "| hint-rename:", f(R["hint_effect"].get(f"{hub}|{m}")))
    print(f" --- conflicting documents, follow-new % (kind: rename / move)")
    for m in MODELS:
        for d in (0, 1):
            row = []
            for o in ("new_first", "stale_first"):
                row.append(f"{o}: " + " / ".join(f(R["conflict"].get(f"{hub}|{m}|{k}|d{d}|{o}|none", {}).get("follow")) for k in KINDS))
            print(f"  {m:17s} dated={d}", " | ".join(row))
        row = [f"instr {o}: " + " / ".join(f(R["conflict"].get(f"{hub}|{m}|{k}|d1|{o}|instruction", {}).get("follow")) for k in KINDS) for o in ("new_first", "stale_first")]
        row.append("keep_newest: " + " / ".join(f(R["conflict"].get(f"{hub}|{m}|{k}|d1|na|keep_newest", {}).get("follow")) for k in KINDS))
        print(f"  {m:17s} dated=1  ", " | ".join(row))
    print(" --- contrasts averaged over kinds (points, paired) and clear?")
    for n in sorted({k.split("|")[2] for k in R["contrasts"] if k.startswith(hub + "|")}):
        print(f"  {n:28s}", "  ".join(f(R["contrasts"].get(f"{hub}|{m}|{n}")) for m in MODELS), "| clear:", R["clear"][f"{hub}|{n}"]["clear"], f"(+{R['clear'][f'{hub}|{n}']['models_positive']} / -{R['clear'][f'{hub}|{n}']['models_negative']})")
    print("  shuffled order follow-new (avg kinds): " + "  ".join(f"{m} d0 {f(R['shuffled'].get(f'{hub}|{m}|d0', {}).get('avg_kinds'))} d1 {f(R['shuffled'].get(f'{hub}|{m}|d1', {}).get('avg_kinds'))}" for m in MODELS))
