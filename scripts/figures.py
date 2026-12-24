#!/usr/bin/env python3
"""Data figures from results/ (written to $FIG_OUT or ../latex/figures): convergence, ranks, shift, layouts."""
import json, os
import matplotlib
if "check_figure" not in globals(): matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
ROOT = os.environ.get("FROA_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("FIG_OUT", os.path.join(os.path.dirname(ROOT), "latex", "figures")); RES = ROOT + "/results"
if "check_figure" not in globals():
    check_figure = lambda *a, **k: None
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
ALG = "v2 FROA AMPO HFPSO PSO WOA DE SHADE LSHADE jSO NLSHADERSP".split(); LAB = {"v2": "FROA-v2", "FROA": "FROA-v1", "LSHADE": "L-SHADE", "NLSHADERSP": "NL-SHADE-RSP"}; lab = lambda a: LAB.get(a, a)
COL = dict(zip(ALG, ["#C8102E", "#E58A95", "#0072B2", "#8C6BB1", "#7A7A7A", "#B8860B", "#2A9D8F", "#4A4A4A", "#111111", "#D55E00", "#5B2A86"])); MK = dict(zip(ALG, "o p s ^ v D P X * < h".split())); LS = dict(zip(ALG, ["-", "--", "-", "--", "--", ":", "-.", (0, (4, 1, 1, 1, 1, 1)), "-", "-.", (0, (3, 1))]))
NUM = json.load(open(RES + "/numbers.json")); W = 5.4
# convergence on CEC2017, D = 30
c = pd.concat([pd.read_csv(f"{RES}/{g}.csv.gz") for g in ("v2_cec17d30", "cec17d30", "new_cec17d30")]); fig, ax = plt.subplots(2, 2, figsize=(W, 4.75), sharex=True, layout="constrained"); t = np.arange(.05, 1.01, .05) * 3
for F, nme, x in zip((1, 5, 12, 26), ("F1 (unimodal)", "F5 (multimodal)", "F12 (hybrid)", "F26 (composition)"), ax.flat):
    for a in ALG:
        y = np.median([[float(v) for v in s.split()] for s in c[(c.F == F) & (c.alg == a)].trace], 0); x.plot(t, np.maximum(y, 1e-8), color=COL[a], ls=LS[a], marker=MK[a], ms=3.2, markevery=4, lw=2 if a == "v2" else 1, label=lab(a), zorder=5 if a == "v2" else 2)
    x.set(yscale="log", title=nme); x.margins(.04)
[x.set_xlabel("Function evaluations ($10^5$)") for x in ax[1]]; fig.supylabel("Median error (31 runs)", fontsize=9); fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=7.5, columnspacing=1.2, handlelength=2.6)
fig.savefig(OUT + "/fig_convergence.png"); check_figure(fig, OUT + "/fig_convergence.png", final_width_in=W, min_pt=7); plt.close(fig)
# mean ranks
S = [("c17", "CEC2017, D = 30"), ("c22a", "CEC2022, D = 10"), ("c22b", "CEC2022, D = 20"), ("shi", "17 functions, shifted"), ("org", "17 functions, centred"), ("dev", "CEC2017, D = 10 (dev.)")]
Z = np.array([[NUM[k]["rank"][a] for a in ALG] for k, _ in S]); fig, x = plt.subplots(figsize=(W, 2.5), layout="constrained"); im = x.imshow(Z, cmap="Blues", vmin=1, vmax=11, aspect="auto")
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]): x.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", color="white" if Z[i, j] > 6.8 else "black", fontsize=7.5, fontweight="bold" if Z[i, j] == Z[i].min() else "normal")
x.set_xticks(range(len(ALG)), map(lab, ALG), rotation=30, ha="right"); x.set_yticks(range(len(S)), [n for _, n in S]); x.tick_params(length=0, labelsize=7.5); [s.set_visible(False) for s in x.spines.values()]; cb = fig.colorbar(im, ax=x, ticks=[1, 3, 5, 7, 9, 11]); cb.set_label("Mean rank (1 = best)", fontsize=7.5); cb.ax.tick_params(labelsize=7)
fig.savefig(OUT + "/fig_ranks.png"); check_figure(fig, OUT + "/fig_ranks.png", final_width_in=W, min_pt=7); plt.close(fig)
# centred against shifted optimum
m = pd.read_csv(RES + "/median_shift.csv"); m = m[~m.F.isin([2, 3, 5])]; FL = 1e-16; TK = [1e-16, 1e-6, 1e4]; TL = ["≤10$^{-16}$", "10$^{-6}$", "10$^4$"]
fig, ax = plt.subplots(3, 4, figsize=(W, 4.4), sharex=True, sharey=True, layout="constrained"); lim = (FL / 40, 3e6)
for a, x in zip(ALG, ax.flat):
    d = m[m.alg == a]; hi = d.shifted > 1e6; x.plot(lim, lim, color="#9A9A9A", lw=.8, zorder=0); x.plot(d.classic.clip(lower=FL)[~hi], d.shifted.clip(lower=FL)[~hi], "o", ms=4.3, mfc="#C8102E" if a == "v2" else "#0072B2", mec="white", mew=.5); x.plot(d.classic.clip(lower=FL)[hi], np.full(hi.sum(), 1e6), "^", ms=5, mfc="#0072B2", mec="white", mew=.5)
    x.set(xscale="log", yscale="log", xlim=lim, ylim=lim, title=lab(a)); x.set_xticks(TK, TL); x.set_yticks(TK, TL); x.minorticks_off()
ax.flat[-1].axis("off"); ax[1, 3].tick_params(labelbottom=True)
fig.supxlabel("Median error, optimum at the origin", fontsize=9); fig.supylabel("Median error, optimum shifted", fontsize=9)
fig.savefig(OUT + "/fig_shift.png"); check_figure(fig, OUT + "/fig_shift.png", final_width_in=W, min_pt=7); plt.close(fig)
# layouts
D = "".join("1" if x in r else "0" for r in [[0, 2, 4, 6], [0, 1, 3, 5]] * 4 for x in range(8)); fig, ax = plt.subplots(1, 3, figsize=(W, 2.15), layout="constrained")
for x, bits, nme in zip(ax, (D, NUM["wind"]["1"]["best"], NUM["wind"]["16"]["best"]), ("Staggered reference", "Best layout, W1", "Best layout, W2")):
    for k in range(9): x.axhline(k - .5, color="#BBBBBB", lw=.6, zorder=0); x.axvline(k - .5, color="#BBBBBB", lw=.6, zorder=0)
    q = [(i % 8, i // 8) for i, b in enumerate(bits) if b == "1"]; x.plot(*zip(*q), "o", color="#0072B2", ms=5); x.set(xlim=(-.5, 7.5), ylim=(7.5, -.5), title=nme, aspect="equal"); x.set_xticks([-.5, 3.5, 7.5], ["0", "2", "4"]); x.set_yticks([-.5, 3.5, 7.5], ["0", "2", "4"]); x.set_xlabel("Distance (km)")
fig.savefig(OUT + "/fig_layout.png"); check_figure(fig, OUT + "/fig_layout.png", final_width_in=W, min_pt=7); plt.close(fig)
