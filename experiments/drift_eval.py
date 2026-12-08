"""Experiment A: documentation-drift benchmark.
For each Torch Hub test question the gold documentation is programmatically mutated, handed to the model as the only
reference, and we measure whether the answer FOLLOWS the new doc or reverts to the STALE (original) value.
Mutations: control (unchanged), rename (fictitious new model name), move (repo changed, model kept: conflicts with
memorised knowledge), swap (doc now describes a sibling real model of the same repo).
Usage: python drift_eval.py <mutation> [limit]"""
import sys, json, re, os, random, time
from common import *
from run_llm import generate, build_prompt


def esc(s):
    return re.escape(s)


def mutate(doc, kind, rng, db):
    d = json.dumps(doc)
    r = re.search(r"repo_or_dir='([^']+)'", doc["api_call"]); m = re.search(r"model='([^']+)'", doc["api_call"])
    if not r or not m:
        return None
    repo, model = r.group(1), m.group(1)
    new_repo, new_model = repo, model
    if kind in ("rename",):
        new_model = model + "_v2"
    elif kind == "move":
        new_repo = "acme-labs/" + repo.split("/")[-1].split(":")[0] + "-mirror"
    elif kind == "swap":
        sib = sorted({re.search(r"model='([^']+)'", x["api_call"]).group(1) for x in db
                      if re.search(r"repo_or_dir='%s'" % esc(repo), x["api_call"]) and x["domain"] == doc["domain"]
                      and re.search(r"model='([^']+)'", x["api_call"])
                      and re.search(r"model='([^']+)'", x["api_call"]).group(1) != model})
        if not sib:
            return None
        new_model = rng.choice(sib)
    elif kind != "control":
        raise ValueError(kind)
    if kind != "control":
        d = re.sub(r"(?<![\w])%s(?![\w])" % esc(model), new_model, d).replace(repo, new_repo)
    return json.loads(d), repo, model, new_repo, new_model


def classify(call, repo, model, new_repo, new_model, kind):
    if call is None:
        return "format_fail"
    s = th_key(call)
    has_new = (new_model in s) and (norm_repo(new_repo) in s)
    if kind == "control":
        return "follow" if has_new else "other"
    stale = (model in s and kind in ("rename", "swap")) or (norm_repo(repo) in s and kind == "move")
    if has_new and not stale:
        return "follow"
    if stale and not has_new:
        return "stale"
    return "mixed_or_other"


def run(kind, limit=None):
    db, qs = load_hub("torchhub")
    rng = random.Random(0)
    out = os.path.join(out_dir(), f"drift_{kind}.jsonl")
    done = {json.loads(l)["i"] for l in open(out)} if os.path.exists(out) else set()
    f = open(out, "a"); t0 = time.time()
    for i, q in enumerate(qs[:limit]):
        if q["gold"] < 0:
            continue
        base_kind = "rename" if kind == "rename_hint" else kind
        mut = mutate(db[q["gold"]], base_kind, rng, db)  # rng consumed deterministically per question
        if mut is None or i in done:
            continue
        doc, repo, model, new_repo, new_model = mut
        question = q["q"] + (f" I used to load it as '{model}'." if kind == "rename_hint" else "")
        text = generate(build_prompt(question, [doc]))
        call = extract_call(text)
        f.write(json.dumps({"i": i, "outcome": classify(call, repo, model, new_repo, new_model, base_kind), "call": call, "old": [repo, model], "new": [new_repo, new_model]}) + "\n"); f.flush()
    f.close()
    rows = [json.loads(l) for l in open(out)]
    n = len(rows); c = {}
    for r in rows:
        c[r["outcome"]] = c.get(r["outcome"], 0) + 1
    report({"mutation": kind, "n": n, **{k: round(v / n, 3) for k, v in sorted(c.items())}, "sec": round(time.time() - t0)}, out)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
