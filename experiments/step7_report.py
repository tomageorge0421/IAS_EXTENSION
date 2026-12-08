"""Step 7 (P5): figures and tables from results/p5_analysis.json only (no model calls). Writes figures/fig7_*.png|pdf and results/step7_tables.md."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, "results"); FIG = os.path.join(H, "figures")
A = json.load(open(os.path.join(RES, "p5_analysis.json")))
HUBS = ["torchhub", "tensorflowhub", "huggingface"]; HT = {"torchhub": "Torch Hub", "tensorflowhub": "TF Hub", "huggingface": "HuggingFace"}
TAGS = ["base", "V0", "V1", "V2"]; TT = {"base": "base (no tuning)", "V0": "V0 tuned, no document", "V1": "V1 tuned, gold document", "V2": "V2 tuned, dense top-1 document"}
COL = {"base": "#888888", "V0": "#4C78A8", "V1": "#E58606", "V2": "#5BA053"}
SETS = ["none", "bm25", "dense", "oracle"]; ST = {"none": "no docs", "bm25": "paper BM25", "dense": "dense", "oracle": "oracle"}
MET = [("halluc", "hallucination"), ("domain", "domain accuracy"), ("exact", "exact match")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "bold"})
def save(fig, n):
    fig.savefig(os.path.join(FIG, n + ".png"), dpi=200, bbox_inches="tight"); fig.savefig(os.path.join(FIG, n + ".pdf"), bbox_inches="tight"); plt.close(fig)
def bars(ax, groups, series, get, ylim=None):
    n = len(series); w = 0.8 / n; x = np.arange(len(groups))
    for k, s in enumerate(series):
        v = [get(g, s) for g in groups]
        ax.bar(x + (k - (n - 1) / 2) * w, [a[0] for a in v], w * 0.92, color=COL[s], label=TT[s], yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": "#333"})
    ax.set_xticks(x); ax.set_xticklabels(groups)
    if ylim: ax.set_ylim(*ylim)

# Figure 7: absolute rates per hub and setting
fig, axs = plt.subplots(3, 3, figsize=(10.5, 8.2), sharey="row")
for r, (m, nm) in enumerate(MET):
    for c, h in enumerate(HUBS):
        ax = axs[r, c]; bars(ax, [ST[s] for s in SETS], TAGS, lambda g, t: A["rates"][f"{t}|{h}|{[k for k, v in ST.items() if v == g][0]}|{m}"], (0, 105))
        if r == 0: ax.set_title(HT[h])
        if c == 0: ax.set_ylabel(nm.capitalize() + " (%)")
hh, _ = axs[0, 0].get_legend_handles_labels(); fig.legend(hh, [TT[t] for t in TAGS], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01)); fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, "fig7_p5_grid")

# Figure 8: conflicts
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
for c, h in enumerate(HUBS):
    ax = axs[c]; bars(ax, ["new doc first", "new doc last"], TAGS, lambda g, t: A["conflict"][f"{t}|{h}|{'new_first' if g == 'new doc first' else 'stale_first'}"], (0, 100)); ax.set_title(HT[h])
    if c == 0: ax.set_ylabel("Follows the new documentation (%)")
hh, _ = axs[0].get_legend_handles_labels(); fig.legend(hh, [TT[t] for t in TAGS], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06)); fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "fig8_p5_conflict")

# Tables
out = []
def tab(title, header, rows, note=""):
    out.append(f"\n### {title}\n"); out.append("| " + " | ".join(header) + " |"); out.append("|" + "|".join(["---"] * len(header)) + "|"); out.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
    if note: out.append(f"\n{note}")
fc = lambda v: f"{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]"
for i, (m, nm) in enumerate(MET):
    tab(f"Table 11{'abc'[i]}. Step 7, {nm} (%), 95% bootstrap CI", ["Hub", "Setting"] + [TT[t] for t in TAGS],
        [[HT[h], ST[s]] + [fc(A["rates"][f"{t}|{h}|{s}|{m}"]) for t in TAGS] for h in HUBS for s in SETS], "Greedy, 3B model (Qwen2.5-Coder-3B-Instruct, 4-bit, MLX). Torch Hub n = 186; TF Hub and HuggingFace n = 300.")
rows = []
for v in ("V0", "V1", "V2"):
    for s in SETS:
        rows.append([TT[v], ST[s]] + [fc(A["pooled"][f"{v}-base|{s}|{m}"]) for m, _ in MET])
tab("Table 12. Step 7, tuned minus base, pooled over hubs (points, paired, 95% CI)", ["Model", "Setting", "Hallucination", "Domain", "Exact"], rows)
rows = [[ST[s]] + [fc(A["pooled"][k]) for k in [f"V2-V1|{s}|{m}" for m, _ in MET]] for s in ("bm25", "dense") if f"V2-V1|{s}|halluc" in A["pooled"]]
rows += [[ST["oracle"] + " (V1 minus V2)"] + [fc(A["pooled"][f"V1-V2|oracle|{m}"]) for m, _ in MET]]
tab("Table 13. Step 7, V2 minus V1 (paper BM25, dense) and V1 minus V2 (oracle), pooled (points)", ["Setting", "Hallucination", "Domain", "Exact"], rows)
rows = [[HT[h], o_t] + [f"{A['conflict'][f'{t}|{h}|{o}'][0]:.1f}" for t in TAGS] for h in HUBS for o, o_t in (("new_first", "new doc first"), ("stale_first", "new doc last"))]
tab("Table 14. Step 7, two dated conflicting documents (rename and move averaged, no strategy): follows the new documentation (%)", ["Hub", "Order"] + [TT[t] for t in TAGS], rows, "100 questions per hub and kind.")
open(os.path.join(RES, "step7_tables.md"), "w").write("# Step 7 tables (generated by step7_report.py from results/p5_analysis.json)\n" + "\n".join(out) + "\n")
print("done", sum(1 for l in out if l.startswith("### ")))
