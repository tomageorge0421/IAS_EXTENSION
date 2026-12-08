"""Step 6: consolidated result tables (markdown), built only from the stored analysis files. Writes results/step6_tables.md."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, "results")
J = lambda n: json.load(open(os.path.join(RES, n))) if os.path.exists(os.path.join(RES, n)) else None
S3, J3, S4, J4, S5 = J("step3_analysis.json"), J("step3_judged_validity.json"), J("step4_analysis.json"), J("step4_judged_validity.json"), J("step5_analysis.json")
HUBS = ["torchhub", "tensorflowhub", "huggingface"]; HT = {"torchhub": "Torch Hub", "tensorflowhub": "TF Hub", "huggingface": "HuggingFace"}
MODELS = ["qwen2.5-coder-7b", "llama3.1-8b", "qwen3-8b"]; MT = {"qwen2.5-coder-7b": "Qwen2.5-Coder", "llama3.1-8b": "Llama 3.1", "qwen3-8b": "Qwen3"}
SETS = ["none_k0", "bm25_paper_k1", "dense_k1", "oracle_k1"]; ST = {"none_k0": "no docs", "bm25_paper_k1": "paper BM25", "dense_k1": "dense", "oracle_k1": "oracle"}
out = []
def tab(title, header, rows, note=""):
    out.append(f"\n### {title}\n"); out.append("| " + " | ".join(header) + " |"); out.append("|" + "|".join(["---"] * len(header)) + "|")
    out.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
    if note: out.append(f"\n{note}")
f1 = lambda v: f"{v[0]:.1f}"; fc = lambda v: f"{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]"

if S3:
    for met, name in (("halluc", "hallucination"), ("domain", "domain accuracy"), ("exact", "exact match")):
        rows = [[HT[h], MT[m]] + [fc(S3["greedy"][f"{h}|{m}|{s}"][met]) for s in SETS] for h in HUBS for m in MODELS]
        base = {"halluc": "", "domain": " Constant-answer baseline (always the commonest domain): " + ", ".join(f"{HT[h]} {S3['baselines'][h]['constant_domain']}" for h in HUBS) + ".",
                "exact": " Constant-answer baseline (always the commonest API): " + ", ".join(f"{HT[h]} {S3['baselines'][h]['constant_exact']}" for h in HUBS) + "."}[met]
        tab(f"Table 1{'abc'[['halluc','domain','exact'].index(met)]}. Step 3, greedy decoding: {name} (%), 95% bootstrap CI over questions", ["Hub", "Model"] + [ST[s] for s in SETS], rows,
            f"Torch Hub n = 186, TF Hub and HuggingFace n = 300 questions.{base}")
    rows = []
    for h in HUBS:
        for m in MODELS:
            for pr, nm in (("dense_k1-bm25_paper_k1", "dense - paper BM25"), ("bm25_paper_k1-none_k0", "paper BM25 - no docs"), ("dense_k1-none_k0", "dense - no docs")):
                d = S3["paired"][f"{h}|{m}|{pr}"]; rows.append([HT[h], MT[m], nm, fc(d["halluc"]), fc(d["domain"]), fc(d["exact"])])
    tab("Table 2. Step 3, paired differences in points (greedy), 95% CI", ["Hub", "Model", "Contrast", "Hallucination", "Domain", "Exact"], rows,
        "A difference is called clear if its CI excludes 0 for at least two of the three models.")
if J3:
    R = J3["both_ge1"]; sets = ["none_k0", "bm25_paper_k1", "dense_k1"]
    rows = [[HT[h], MT[m]] + [fc(R["rates"][f"{h}|{m}|{s}"]) for s in sets] for h in HUBS for m in MODELS] + [["All hubs", MT[m]] + [fc(R["pooled_over_hubs"][f"{m}|{s}"]) for s in sets] for m in MODELS]
    tab("Table 3. LLM-judged valid answers (%), Step 3 greedy answers, 50 questions per hub", ["Hub", "Model"] + [ST[s] for s in sets], rows,
        f"Valid = both LLM annotators score at least 1; hallucinations count as invalid, exact matches as valid. Annotator agreement on {J3['n_labelled_pairs']} pairs: kappa {J3['agreement']['kappa_3level']} (three levels), {J3['agreement']['kappa_ge1']} (valid / not valid).")
    tab("Table 3b. Judged validity, dense minus paper BM25 (points), pooled over hubs", ["Model", "dense - paper BM25", "paper BM25 - no docs", "dense - no docs"],
        [[MT[m]] + [fc(R["pooled_over_hubs"][f"{m}|{p}"]) for p in ("dense_k1-bm25_paper_k1", "bm25_paper_k1-none_k0", "dense_k1-none_k0")] for m in MODELS])
if S4:
    ARMS = [("cand_q", "candidates by question"), ("retry", "retry only"), ("cand_c", "candidates by flagged call")]
    for met, name in (("halluc", "hallucination"), ("domain", "domain accuracy"), ("exact", "exact match")):
        rows = []
        for h in HUBS:
            for m in MODELS:
                row = [HT[h], MT[m], f1(S4["before_after"][f"{h}|{m}|none_k0|cand_q"][met]["before"])]
                row += [f1(S4["before_after"][f"{h}|{m}|none_k0|{a}"][met]["after"]) for a, _ in ARMS]; rows.append(row)
        tab(f"Table 4{'abc'[['halluc','domain','exact'].index(met)]}. Step 4, no documents: {name} (%) before and after one repair round", ["Hub", "Model", "before"] + [n for _, n in ARMS], rows)
    rows = []
    for h in HUBS:
        for m in MODELS:
            for s in ("bm25_paper_k1", "dense_k1"):
                b = S4["before_after"][f"{h}|{m}|{s}|cand_q"]; rows.append([HT[h], MT[m], ST[s], f1(b["halluc"]["before"]), f1(b["halluc"]["after"]), f1(b["domain"]["before"]), f1(b["domain"]["after"]), S4["cost"][f"{h}|{m}|{s}|cand_q"]])
    tab("Table 4d. Step 4, repair with documents (candidates by question)", ["Hub", "Model", "Setting", "halluc before", "halluc after", "domain before", "domain after", "extra calls / question"], rows)
    rows = [[HT[h], MT[m]] + [fc(S4["none_repair_vs_dense"][f"{h}|{m}"][x]) for x in ("halluc", "domain", "exact")] + [S4["cost"][f"{h}|{m}|none_k0|cand_q"]] for h in HUBS for m in MODELS]
    tab("Table 5. No documents + repair (candidates by question) minus dense top-1 without repair (points, 95% CI)", ["Hub", "Model", "Hallucination", "Domain", "Exact", "extra calls / question"], rows)
if J4:
    R = J4["both_ge1"]
    rows = [[HT[h], MT[m]] + [f"{R['rates'][f'{h}|{m}|{s}']['before'][0]:.0f} -> {R['rates'][f'{h}|{m}|{s}']['after'][0]:.0f}" for s in ("none_k0", "bm25_paper_k1", "dense_k1")] + [fc(R["none_repaired_vs_dense"][f"{h}|{m}"])] for h in HUBS for m in MODELS]
    rows += [["All hubs", MT[m]] + [f"{R['pooled_over_hubs'][f'{m}|{s}']['before'][0]:.1f} -> {R['pooled_over_hubs'][f'{m}|{s}']['after'][0]:.1f}" for s in ("none_k0", "bm25_paper_k1", "dense_k1")] + [fc(R["pooled_over_hubs"][f"{m}|none_repaired-dense"])] for m in MODELS]
    tab("Table 6. LLM-judged valid answers (%) before -> after repair (candidates by question)", ["Hub", "Model", "no docs", "paper BM25", "dense", "no docs + repair minus dense (points)"], rows)
if S5:
    for hub in HUBS:
        muts = [m for m in ["control", "rename", "move", "swap", "version", "rename_hint"] if any(k.startswith(f"{hub}|") and k.endswith("|" + m) for k in S5["single"])]
        if muts:
            tab(f"Table 7 ({HT[hub]}). Step 5, one changed document: follows the new documentation (%), 95% CI", ["Model"] + muts,
                [[MT[m]] + [fc(S5["single"][f"{hub}|{m}|{x}"]["follow"]) if f"{hub}|{m}|{x}" in S5["single"] else "n/a" for x in muts] for m in MODELS])
    cells = [("rename", 0, "new_first", "none"), ("rename", 0, "stale_first", "none"), ("move", 0, "new_first", "none"), ("move", 0, "stale_first", "none"),
             ("rename", 1, "new_first", "none"), ("rename", 1, "stale_first", "none"), ("move", 1, "new_first", "none"), ("move", 1, "stale_first", "none")]
    for hub in HUBS:
        if any(k.startswith(f"{hub}|") for k in S5["conflict"]):
            tab(f"Table 8 ({HT[hub]}). Step 5, two conflicting documents (no strategy): follows the new documentation (%)", ["Model"] + [f"{k}, {'dated' if d else 'undated'}, new doc {'first' if o == 'new_first' else 'last'}" for k, d, o, s in cells],
                [[MT[m]] + [f1(S5["conflict"][f"{hub}|{m}|{k}|d{d}|{o}|{s}"]["follow"]) if f"{hub}|{m}|{k}|d{d}|{o}|{s}" in S5["conflict"] else "n/a" for k, d, o, s in cells] for m in MODELS])
            tab(f"Table 9 ({HT[hub]}). Step 5, strategies in dated conflicts: follows the new documentation (%)", ["Model", "instruction, new first", "instruction, new last", "keep newest only (rename)", "keep newest only (move)"],
                [[MT[m]] + [f1(S5["conflict"][f"{hub}|{m}|{k}|d1|{o}|instruction"]["follow"]) if f"{hub}|{m}|{k}|d1|{o}|instruction" in S5["conflict"] else "n/a" for o in ("new_first", "stale_first") for k in ("rename",)] +
                 [f1(S5["conflict"][f"{hub}|{m}|{k}|d1|na|keep_newest"]["follow"]) if f"{hub}|{m}|{k}|d1|na|keep_newest" in S5["conflict"] else "n/a" for k in ("rename", "move")] for m in MODELS],
                "Instruction columns show the rename conflicts; move conflicts are in the JSON (`results/step5_analysis.json`).")
    rows = [[HT[h], n] + [fc(S5["contrasts"][f"{h}|{m}|{n}"]) if f"{h}|{m}|{n}" in S5["contrasts"] and S5["contrasts"][f"{h}|{m}|{n}"] else "n/a" for m in MODELS] + ["yes" if S5["clear"].get(f"{h}|{n}", {}).get("clear") else "no"]
            for h in HUBS for n in sorted({k.split("|")[2] for k in S5["contrasts"] if k.startswith(h + "|")})]
    tab("Table 10. Step 5, paired contrasts averaged over rename and move (points, 95% CI)", ["Hub", "Contrast"] + [MT[m] for m in MODELS] + ["clear (2 of 3 models)"], rows,
        "position = new document last minus first; dates = dated minus undated; instruction / keep newest = strategy minus no strategy, same order.")
open(os.path.join(RES, "step6_tables.md"), "w").write("# Consolidated tables (generated by step6_tables.py from the stored analysis files)\n" + "\n".join(out) + "\n")
print("tables written:", sum(1 for l in out if l.startswith("### ")))
