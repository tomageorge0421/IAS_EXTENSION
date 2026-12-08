"""Step 7 (P5): evaluate the 4-bit base or a LoRA-tuned model through MLX with the Step 3 / Step 5 pipeline (ANALYSIS_PLAN.md section 10).
Usage: python p5_eval.py <tag> <adapter_dir|none> grid  [limit] [settings, comma separated]
       python p5_eval.py <tag> <adapter_dir|none> conflict
Output: results/p5/<tag>_t0_r0/ (same file names and row schema as Steps 3 and 5). Resumable; `limit` = first N questions of each test set (early slice).
Needs Ollama running (query embeddings for the dense retriever)."""
import os, sys, json, time, random
tag, adapter, part = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ.update({"GORILLA_PHASE": "p5", "GORILLA_MODEL": tag, "GORILLA_TEMP": "0", "GORILLA_REP": "0"})
from common import *
import run_llm, generic_run, drift_step5
from run_llm import build_prompt, SYS
from generic_run import SYSTEMS, GenericScorer, first_call_line
from p5_data import MODEL_HF
from mlx_lm import load, generate as mlx_generate
from mlx_lm.sample_utils import make_sampler

model, tok = load(MODEL_HF, adapter_path=None if adapter == "none" else adapter)
SAMPLER = make_sampler(temp=0.0)


def gen(prompt, system=SYS, qi=0):
    p = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    return mlx_generate(model, tok, prompt=p, max_tokens=160, sampler=SAMPLER, verbose=False)


run_llm.generate = generic_run.generate = drift_step5.generate = gen
CFG = {"none": ("none", 0), "bm25": ("bm25_paper", 1), "dense": ("dense", 1), "oracle": ("oracle", 1)}


def items(hub, db, qs):
    if hub == "torchhub":
        return list(enumerate(qs))
    sc = GenericScorer(db); pool = [(i, q) for i, q in enumerate(qs) if q["gold"] >= 0 and sc.ids[q["gold"]]]
    return random.Random(0).sample(pool, 300)


def grid(limit, settings):
    for hub in HUBS:
        db, qs = load_hub(hub); sc = TorchScorer(db) if hub == "torchhub" else GenericScorer(db); its = items(hub, db, qs)
        for s in settings:
            name, k = CFG[s]; ret = None if name in ("none", "oracle") else RETRIEVERS[name](db)
            out = os.path.join(out_dir(), f"llm_{hub}_{name}_k{k}.jsonl")
            done = {json.loads(l)["i"] for l in open(out)} if os.path.exists(out) else set()
            f = open(out, "a"); t0 = time.time(); n_new = 0
            for i, q in its[:limit]:
                if i in done: continue
                docs = [] if name == "none" else [db[q["gold"]]] if name == "oracle" else [db[j] for j in rank(ret, q["q"])[:k]]
                text = gen(build_prompt(q["q"], docs), SYSTEMS.get(hub, SYS), qi=i)
                line = extract_call(text) if hub == "torchhub" else first_call_line(text)
                r = sc.score(line, q["gold"], q["domain"]); r.update({"i": i, "call": line, "raw": text}); f.write(json.dumps(r) + "\n"); f.flush(); n_new += 1
            f.close(); rows = [json.loads(l) for l in open(out)]; N = max(1, len(rows))
            report({"p5": "grid", "hub": hub, "config": f"{name}_k{k}", "n": len(rows), "new": n_new, "halluc": round(sum(r["halluc"] for r in rows) / N, 3),
                    "domain_acc": round(sum(r["domain_ok"] for r in rows) / N, 3), "exact_acc": round(sum(r["exact_ok"] for r in rows) / N, 3), "sec": round(time.time() - t0)}, out)


def conflict():
    for hub in HUBS:
        for kind in ("rename", "move"):
            for order in ("new_first", "stale_first"):
                drift_step5.run_conflict(hub, kind, 1, order, "none")


if __name__ == "__main__":
    if part == "grid":
        grid(int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "all" else None, sys.argv[5].split(",") if len(sys.argv) > 5 else list(CFG))
    else:
        conflict()
