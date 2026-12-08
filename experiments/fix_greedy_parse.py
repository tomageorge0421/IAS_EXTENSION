"""Fix of 2026-11-14 for the Step 3 greedy runs on TF Hub / HuggingFace: rows whose stored first line is not a call
(import line, comment, text) are regenerated (greedy decoding is deterministic), the raw reply is stored and the reply is
re-parsed with the corrected parser. Originals are copied to results/main_v1_parse/. Usage: GORILLA_MODEL=... python fix_greedy_parse.py"""
import json, os, re, shutil, random
from common import *
from run_llm import generate, build_prompt
from generic_run import SYSTEMS, GenericScorer, first_line_v1, first_call_line
assert TEMP == 0 and REP == 0 and PHASE == "main"
bak = os.path.join(RES, "main_v1_parse", os.path.basename(out_dir())); os.makedirs(bak, exist_ok=True)
for hub in ("tensorflowhub", "huggingface"):
    db, qs = load_hub(hub); scorer = GenericScorer(db)
    for name, k in (("none", 0), ("bm25_paper", 1), ("dense", 1), ("oracle", 1)):
        fn = f"llm_{hub}_{name}_k{k}.jsonl"; path = os.path.join(out_dir(), fn)
        if not os.path.exists(os.path.join(bak, fn)): shutil.copy(path, os.path.join(bak, fn))
        rows = [json.loads(l) for l in open(path)]
        ret = None if name in ("none", "oracle") else RETRIEVERS[name](db)
        n_aff = n_same = n_changed = n_fixed = 0
        for r in rows:
            c = r["call"]
            if c is None or "raw" in r or ("(" in c and not re.match(r"(from|import)\s|#", c)): continue
            n_aff += 1; q = qs[r["i"]]
            docs = [] if name == "none" else [db[q["gold"]]] if name == "oracle" else [db[j] for j in rank(ret, q["q"])[:k]]
            text = generate(build_prompt(q["q"], docs), SYSTEMS[hub], qi=r["i"])
            same = first_line_v1(text) == c; n_same += same
            line = first_call_line(text) if same else c      # if the reply is not reproduced, keep the old row untouched
            s = scorer.score(line, q["gold"], q["domain"])
            n_changed += line != c; n_fixed += (r["halluc"] and not s["halluc"])
            r.update(s); r.update({"call": line, "call_v1": c, "raw": text, "reproduced": bool(same)})
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        os.replace(tmp, path); N = len(rows)
        report({"fix": "greedy_parse", "hub": hub, "config": f"{name}_k{k}", "n": N, "affected": n_aff, "reproduced": n_same, "call_changed": n_changed, "halluc_removed": n_fixed,
                "halluc": round(sum(r["halluc"] for r in rows) / N, 3), "domain_acc": round(sum(r["domain_ok"] for r in rows) / N, 3), "exact_acc": round(sum(r["exact_ok"] for r in rows) / N, 3)}, path)
