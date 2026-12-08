"""Step 4 (P3): verify-and-repair on Step 3 greedy answers. Design: ANALYSIS_PLAN.md section 8.
Usage: python repair_eval.py <hub> <none_k0|bm25_paper_k1|dense_k1> <retry|cand_q|cand_c> [limit] [--dry]
Reads  results/main/<model>_t0_r0/llm_<hub>_<setting>.jsonl
Writes <out_dir()>/repair_<arm>_<hub>_<setting>.jsonl  (one row per flagged answer; unflagged answers are unchanged)."""
import sys, json, os, time
from common import *
from run_llm import SYS as TORCH_SYS, build_prompt
from generic_run import SYSTEMS, GenericScorer, first_call_line

HUB_NAME = {"torchhub": "PyTorch Hub", "tensorflowhub": "TensorFlow Hub", "huggingface": "Hugging Face Hub"}
K_CAND = 3


def feedback(hub, cands):
    msg = f"The API in your answer is not in the {HUB_NAME[hub]} API catalogue we use."
    if cands:
        msg += " These APIs are in the catalogue and may fit the request:\n" + "\n".join(json.dumps(d) for d in cands) + "\nAnswer again with exactly one call, using one of these APIs if it is suitable."
    else:
        msg += " Answer again with exactly one call that loads a model from that catalogue."
    return msg + " Reply with only the call, no explanation."


def chat(messages):
    r = requests.post(f"{OLLAMA}/api/chat", json={"model": MODEL, "stream": False, **chat_extras(), "messages": messages,
        "options": {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 160}}, timeout=900)
    r.raise_for_status()
    return r.json()["message"]["content"]


def run(hub, setting, arm, limit=None, dry=False):
    assert arm in ("retry", "cand_q", "cand_c") and TEMP == 0 and REP == 0
    db, qs = load_hub(hub)
    torch = hub == "torchhub"
    scorer = TorchScorer(db) if torch else GenericScorer(db)
    system = TORCH_SYS if torch else SYSTEMS[hub]
    src = os.path.join(RES, "main", f"{model_tag()}_t0_r0", f"llm_{hub}_{setting}.jsonl")
    rows = [json.loads(l) for l in open(src)]
    flagged = [r for r in rows if r["halluc"] or not r["parsed"]][:limit]
    name = setting.rsplit("_k", 1)[0]
    ret = None if name == "none" else RETRIEVERS[name](db)
    dense = ret if name == "dense" else (Dense(db) if arm != "retry" else None)
    out = os.path.join(out_dir(), f"repair_{arm}_{hub}_{setting}.jsonl")
    done = {json.loads(l)["i"] for l in open(out)} if os.path.exists(out) and not dry else set()
    f = None if dry else open(out, "a"); t0 = time.time()
    for r in flagged:
        i = r["i"]; q = qs[i]
        if i in done:
            continue
        docs = [] if ret is None else [db[j] for j in rank(ret, q["q"])[:1]]
        before = r.get("raw") or r["call"] or ""
        cq = None if arm == "retry" else q["q"] if arm == "cand_q" or not r["call"] else r["call"]
        cand_idx = [int(j) for j in rank(dense, cq)[:K_CAND]] if cq else []
        messages = [{"role": "system", "content": system}, {"role": "user", "content": build_prompt(q["q"], docs)},
                    {"role": "assistant", "content": before}, {"role": "user", "content": feedback(hub, [db[j] for j in cand_idx])}]
        if dry:
            print(json.dumps(messages, indent=1)[:3000], "\n-----"); continue
        text = chat(messages)
        call = extract_call(text) if torch else first_call_line(text)
        s = scorer.score(call, q["gold"], q["domain"])
        s.update({"i": i, "arm": arm, "call_before": r["call"], "call": call, "raw": text, "cands": cand_idx, "gold_in_cands": q["gold"] in cand_idx})
        f.write(json.dumps(s) + "\n"); f.flush()
    if dry:
        return
    f.close()
    rep = {json.loads(l)["i"]: json.loads(l) for l in open(out)}
    N = len(rows); n = len(rep)
    final = [rep.get(r["i"], r) for r in rows] if n == len([r for r in rows if r["halluc"] or not r["parsed"]]) else None
    summ = {"hub": hub, "setting": setting, "arm": arm, "n": N, "flagged": n, "extra_calls_per_q": round(n / N, 3),
            "repaired_still_halluc": sum(x["halluc"] or not x["parsed"] for x in rep.values()),
            "repaired_domain_ok": sum(x["domain_ok"] for x in rep.values()), "repaired_exact_ok": sum(x["exact_ok"] for x in rep.values()), "sec": round(time.time() - t0)}
    if final:
        for k, key in (("halluc", "halluc"), ("domain_acc", "domain_ok"), ("exact_acc", "exact_ok")):
            summ[k + "_before"] = round(sum(r[key] for r in rows) / N, 3); summ[k + "_after"] = round(sum(r[key] for r in final) / N, 3)
    report(summ, out)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--dry"]
    run(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else None, "--dry" in sys.argv)
