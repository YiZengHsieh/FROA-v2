#!/usr/bin/env python3
"""Statistics, LaTeX tables and numbers.json from results/*.csv.gz. Tables go to $TEX_OUT or ../latex/generated."""
import json, os, subprocess
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R, OUT = ROOT + "/results", os.environ.get("TEX_OUT", os.path.join(os.path.dirname(ROOT), "latex", "generated")); os.makedirs(OUT, exist_ok=True)
ALG = "v2 FROA AMPO HFPSO PSO WOA DE SHADE LSHADE jSO NLSHADERSP".split(); NC = len(ALG)
LAB = {"v2": "FROA-v2", "FROA": "FROA-v1", "LSHADE": "L-SHADE", "NLSHADERSP": "NL-SHADE-RSP"}; lab = lambda a: LAB.get(a, a); M = {}
def load(*g): return pd.concat([pd.read_csv(f"{R}/{x}.csv.gz") for x in g], ignore_index=True)
def sci(v):
    if v == 0: return "0"
    if 1e-2 <= abs(v) < 1e4: return f"{v:.2f}" if abs(v) < 1000 else f"{v:.0f}"
    m, e = f"{v:.2e}".split("e"); return rf"{m}e{int(e):+03d}"
pv = lambda p: "$<$0.001" if p < 1e-3 else f"{p:.3f}"
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty(len(p)); m = 0
    for k, i in enumerate(o): m = max(m, min(1, (len(p) - k) * p[i])); q[i] = m
    return q
def w(n, s): open(f"{OUT}/{n}.tex", "w").write(s)
def box(rows, spec, cap, label, sep=4, side=False, foot=""):
    env, width = ("sidewaystable", r"\textheight") if side else ("table", r"\textwidth")
    return "\n".join([rf"\begin{{lrbox}}{{\tblbox}}\setlength{{\tabcolsep}}{{{sep}pt}}\begin{{tabular}}{{{spec}}}", r"\toprule", *rows, r"\botrule", r"\end{tabular}\end{lrbox}", rf"\begin{{{env}}}" + ("" if side else "[htbp]"), rf"\caption{{{cap}}}\label{{{label}}}", rf"\begin{{tabular}}{{@{{}}c@{{}}}}\resizebox{{{width}}}{{!}}{{\usebox{{\tblbox}}}}\end{{tabular}}", rf"\end{{{env}}}", ""])
def meanrows(d, algs, std=True):
    mu = d.pivot_table(index="F", columns="alg", values="err", aggfunc="mean")[algs]; sd = d.pivot_table(index="F", columns="alg", values="err", aggfunc="std")[algs]; L = []
    for f in mu.index:
        b = mu.loc[f].min(); L.append(f"F{f} & " + " & ".join((rf"\textbf{{{sci(v)}}}" if v == b else sci(v)) + (f" ({sci(s)})" if std else "") for v, s in zip(mu.loc[f], sd.loc[f])) + r"\\")
    return L
def compare(d, algs, ref):
    mu = d.pivot_table(index="F", columns="alg", values="err", aggfunc="mean")[algs]; rk = mu.rank(axis=1); fr = stats.friedmanchisquare(*[mu[a] for a in algs]); T, P = {}, {}
    for a in algs:
        if a == ref: continue
        t = [0, 0, 0]
        for f in mu.index:
            x = d[(d.F == f) & (d.alg == ref)].err.values; y = d[(d.F == f) & (d.alg == a)].err.values; assert len(x) == len(y) == 31
            p = 1. if np.array_equal(np.sort(x), np.sort(y)) or np.ptp(np.r_[x, y]) == 0 else stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
            t[1 if p >= .05 else (0 if stats.rankdata(np.r_[x, y])[:31].mean() < 31.5 else 2)] += 1
        dif = (np.log10(mu[ref] + 1e-8) - np.log10(mu[a] + 1e-8)).values; T[a] = t; P[a] = 1. if np.all(dif == 0) else stats.wilcoxon(dif).pvalue
    q = holm(list(P.values())); return dict(rank=rk.mean().to_dict(), tally=T, pH=dict(zip(P, q)), chi2=fr.statistic, p=fr.pvalue, n=len(mu))
# ---------------------------------------------------------------- benchmark suites
c = load("v2_classic", "classic", "new_classic"); c.err = c.err.clip(lower=0); c.loc[(c.F == 2) & (c.err < 1e-8), "err"] = 0
S = {"dev": load("v2_cec17d10", "cec17d10", "new_cec17d10"), "c17": load("v2_cec17d30", "cec17d30", "new_cec17d30"), "c22a": load("v2_cec22", "cec22", "new_cec22"), "c22b": load("cec22d20", "new_cec22d20"), "org": c[c.suite == "classic"], "shi": c[c.suite == "shifted"]}
BUD = {"dev": 100000, "c17": 300000, "c22a": 200000, "c22b": 1000000}
for k, b in BUD.items(): assert (S[k].fe == b).all(), k
for k in ("org", "shi"): assert (S[k].fe == np.where(S[k].F <= 5, 20000, 300000)).all()
NAME = {"c17": "CEC2017, $D=30$", "c22a": "CEC2022, $D=10$", "c22b": "CEC2022, $D=20$", "org": "17 functions, centred", "shi": "17 functions, shifted", "dev": "CEC2017, $D=10^*$"}
rows = ["Test set & & " + " & ".join(map(lab, ALG)) + r"\\", r"\midrule"]
for k in NAME:
    r = compare(S[k], ALG, "v2"); M[k] = r; best = min(r["rank"].values())
    rows += [f"{NAME[k]} & Rank & " + " & ".join(rf"\textbf{{{r['rank'][a]:.2f}}}" if r["rank"][a] == best else f"{r['rank'][a]:.2f}" for a in ALG) + r"\\", f"({r['n']} functions) & " + r"$+/\approx/-$ & -- & " + " & ".join("/".join(map(str, r["tally"][a])) for a in ALG[1:]) + r"\\", r" & $p_{\mathrm{H}}$ & -- & " + " & ".join(pv(r["pH"][a]) for a in ALG[1:]) + r"\\"] + ([r"\midrule"] if k != "dev" else [])
w("tab_stats", box(rows, "@{}ll" + "c" * NC + "@{}", r"Statistical comparison. Rank: mean Friedman rank (1 is best, bold: best in the set). $+/\approx/-$: number of functions on which FROA-v2 is significantly better than, not different from, or significantly worse than the competitor (two-sided Wilcoxon rank-sum test, 31 runs, $\alpha=0.05$). $p_{\mathrm{H}}$: Holm-corrected Wilcoxon signed-rank test over the functions. $^*$Development set, used for the design of FROA-v2", "tab:stats", 5, True))
head = ["Func. & " + " & ".join(map(lab, ALG)) + r"\\", r"\midrule"]; cap = r"mean (standard deviation) of the error over 31 runs. Bold: smallest mean"
w("tab_c17", box(head + meanrows(S["c17"], ALG), "@{}l" + "c" * NC + "@{}", r"CEC2017, $D=30$, $3\times10^5$ evaluations: " + cap, "tab:c17", 3, True))
two = [r"\multicolumn{12}{@{}l}{\textit{$D=10$, $2\times10^5$ evaluations}}\\"] + meanrows(S["c22a"], ALG) + [r"\midrule", r"\multicolumn{12}{@{}l}{\textit{$D=20$, $10^6$ evaluations}}\\"] + meanrows(S["c22b"], ALG)
w("tab_c22", box(head + two, "@{}l" + "c" * NC + "@{}", "CEC2022: " + cap, "tab:c22", 3, True))
md = c.groupby(["suite", "F", "alg"]).err.median().unstack("suite").reset_index(); md.to_csv(R + "/median_shift.csv", index=False)
for k in S: S[k].groupby(["F", "alg"]).err.agg(["mean", "std", "median", "min", "max"]).to_csv(f"{R}/summary_{k}.csv")
# ---------------------------------------------------------------- ablations
def abl(name, d, order, desc, ref, cap, label):
    r = compare(d, order, ref); M[name] = r; best = min(r["rank"].values())
    L = [r"Variant & Change & Rank & $+/\approx/-$ & $p_{\mathrm{H}}$\\", r"\midrule"] + [f"{desc[a][0]} & {desc[a][1]} & " + (rf"\textbf{{{r['rank'][a]:.2f}}}" if r["rank"][a] == best else f"{r['rank'][a]:.2f}") + (" & -- & --" if a == ref else f" & {'/'.join(map(str, r['tally'][a]))} & {pv(r['pH'][a])}") + r"\\" for a in order]
    w(name, "\n".join([r"\begin{table}[htbp]", rf"\caption{{{cap}}}\label{{{label}}}", r"\tabfont\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}llccc@{}}", r"\toprule", *L, r"\botrule", r"\end{tabular}", r"\end{table}", ""]))
D1 = {"FROA": ("FROA-v1", "As specified"), "noTurn": ("No permutation", r"$\phi=0$"), "noElite": ("No elite stage", r"no Eq.~(\ref{eq:v1elite})"), "noImmune": ("Fixed population", "$N=1000$"), "noTV": ("Constant coefficients", "$w=0.25$, $c_1=c_2=0.5$"), "rand": ("Random coefficients", r"$c_1,c_2,\hat c_2$ multiplied by $2r$, $r\sim U(0,1)$"), "thr25": ("Earlier elite stage", r"$\tau=0.25$"), "thr75": ("Later elite stage", r"$\tau=0.75$")}
note = r"Rank: mean Friedman rank among the variants. $+/\approx/-$: functions on which the full version is significantly better than, not different from, or worse than the variant"
abl("tab_abl1", load("ablation"), list(D1), D1, "FROA", r"Diagnosis of FROA-v1 on the 29 CEC2017 functions, $D=10$, $10^5$ evaluations, 31 runs. " + note, "tab:abl1")
D2 = {"v2": ("FROA-v2", "Full version"), "v2:rnd=0": ("No random coefficients", "$r_1=r_2=0.5$"), "v2:eliteMode=0": ("Global best only", r"$\mathbf{p}_e=\mathbf{g}$"), "v2:fuse=0:ad=0": ("No fusion", "$q=0$"), "v2:fuse=1:ad=0": ("Fusion only", "$q=1$, no swarm move"), "v2:ad=0": ("No adaptation", "$q=0.5$, $CR$ uniform"), "v2:phi=0": ("No permutation", r"$\phi=0$"), "v2:delta=0": ("No diversity condition", r"$\delta=0$"), "v2:reduce=0": ("Fixed population", "$N=N_0$")}
a2 = load("ablation2"); a2.err = a2.err.clip(lower=0); a2.loc[a2.suite == "shifted", "F"] += 100; a2.loc[(a2.F == 102) & (a2.err < 1e-8), "err"] = 0
abl("tab_abl2", a2, list(D2), D2, "v2", r"Ablation of FROA-v2 on 29 test functions (CEC2022 with $D=10$ and the 17 shifted functions), 31 runs. " + note, "tab:abl2")
# ---------------------------------------------------------------- dispatch
e = load("ed", "new_app"); e = e[e.suite != "wind"]; assert (e.fe == 200000).all(); G3 = [(100, 600, .001562, 7.92, 561, 300, .0315), (100, 400, .00194, 7.85, 310, 200, .042), (50, 200, .00482, 7.97, 78, 150, .063)]; U = json.load(open(ROOT + "/data/units40.json"))["std"]
cost = lambda un, P: sum(float(a) * p * p + float(b) * p + float(c_) + abs(float(e_) * np.sin(float(f) * (float(lo) - p))) for (lo, hi, a, b, c_, e_, f), p in zip(un, P))
L = [r"System & Algorithm & Best & Mean & Worst & Std. & $p_{\mathrm{H}}$\\", r"\midrule"]; M["ed"] = {}
for s, un, dem, nm in (("ed3r", G3, 850, "3 units"), ("ed40r", U, 10500, "40 units")):
    q = e[e.suite == s]; g = q.groupby("alg").err.agg(["min", "mean", "max", "std"]).loc[ALG]; X = np.array([list(map(float, t.split())) for t in q.trace]); lo, hi = np.array([[float(u[0]), float(u[1])] for u in un]).T
    M["ed"][s] = dict(g=g.to_dict("index"), mismatch=float(np.abs(X.sum(1) - dem).max()), viol=float(np.maximum(lo - X, X - hi).max()), recost=float(max(abs(cost(un, x) - v) for x, v in zip(X, q.err))), rank=g["mean"].rank().to_dict())
    ref = q[q.alg == "v2"].err.values; ph = holm([stats.mannwhitneyu(ref, q[q.alg == a].err.values).pvalue for a in ALG[1:]]); M["ed"][s]["pH"] = dict(zip(ALG[1:], ph))
    for i, a in enumerate(ALG): r = g.loc[a]; L.append((nm if i == 0 else "") + f" & {lab(a)} & " + " & ".join(rf"\textbf{{{r[k]:.2f}}}" if round(r[k], 2) == round(g[k].min(), 2) else f"{r[k]:.2f}" for k in ("min", "mean", "max")) + f" & {r['std']:.2f} & " + ("--" if a == "v2" else pv(ph[i - 1])) + r"\\")
    if s == "ed3r": L.append(r"\midrule")
w("tab_ed", "\n".join([r"\begin{table}[htbp]", r"\caption{Economic dispatch with power-balance repair, $2\times10^5$ evaluations, 31 runs: cost in \$/h. Bold: smallest value in the block. $p_{\mathrm{H}}$: Holm-corrected rank-sum test against FROA-v2}\label{tab:ed}", r"\tabfont\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}llccccc@{}}", r"\toprule", *L, r"\botrule", r"\end{tabular}", r"\end{table}", ""]))
# ---------------------------------------------------------------- wind farm
v = load("wind", "new_app"); v = v[v.suite == "wind"].copy(); assert (v.fe == 50000).all(); v.err = -v.err / 1000; DEM = "".join("1" if x in r else "0" for r in [[0, 2, 4, 6], [0, 1, 3, 5]] * 4 for x in range(8)); L = [r"Case & Layout or algorithm & Best & Mean & Worst & Std. & $p_{\mathrm{H}}$\\", r"\midrule"]; M["wind"] = {}
for d, nm in ((1, "W1: one direction"), (16, "W2: 16 directions")):
    q = v[v.F == d]; g = q.groupby("alg").err.agg(["max", "mean", "min", "std"]).loc[ALG]; pw = float(subprocess.run([ROOT + "/bench17", "wind", str(d), "64", "10", "1", "MASK"], input=DEM, capture_output=True, text=True).stdout) / 1000; bm = q.loc[q.err.idxmax(), "trace"]
    assert all(str(t).zfill(64).count("1") == 32 for t in q.trace); M["wind"][d] = dict(g=g.to_dict("index"), demo=pw, best=str(bm).zfill(64), nbest={a: int((q[q.alg == a].err > q.err.max() - 1e-6).sum()) for a in ALG})
    ref = q[q.alg == "v2"].err.values; pp = [1. if np.ptp(np.r_[ref, q[q.alg == a].err.values]) < 1e-9 else stats.mannwhitneyu(ref, q[q.alg == a].err.values).pvalue for a in ALG[1:]]; ph = holm(pp); M["wind"][d]["pH"] = dict(zip(ALG[1:], ph)); L.append(f"{nm} & Staggered reference & {pw:.3f} & -- & -- & -- & --" + r"\\")
    for i, a in enumerate(ALG): r = g.loc[a]; L.append(f" & {lab(a)} & " + " & ".join(rf"\textbf{{{r[k]:.3f}}}" if round(r[k], 3) == round(g[k].max(), 3) else f"{r[k]:.3f}" for k in ("max", "mean", "min")) + f" & {r['std']:.3f} & " + ("--" if a == "v2" else pv(ph[i - 1])) + r"\\")
    if d == 1: L.append(r"\midrule")
w("tab_wind", "\n".join([r"\begin{table}[htbp]", r"\caption{Wind-farm layout, $5\times10^4$ evaluations, 31 runs: mean farm power in MW at 10~m/s. Bold: largest value in the block. $p_{\mathrm{H}}$: Holm-corrected rank-sum test against FROA-v2}\label{tab:wind}", r"\tabfont\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}llccccc@{}}", r"\toprule", *L, r"\botrule", r"\end{tabular}", r"\end{table}", ""]))
# ---------------------------------------------------------------- influence of the repair rule
q = load("repair"); assert (q.fe == 200000).all(); q = pd.concat([q, e[e.suite == "ed40r"]]); X = np.array([list(map(float, t.split())) for t in q.trace]); lo, hi = np.array([[float(u[0]), float(u[1])] for u in U]).T
M["repair_check"] = dict(mismatch=float(np.abs(X.sum(1) - 10500).max()), viol=float(np.maximum(lo - X, X - hi).max()), recost=float(max(abs(cost(U, x) - t) for x, t in zip(X, q.err))))
g = q.groupby(["suite", "alg"]).err.mean().unstack("suite")[["ed40r", "ed40qr", "ed40sr"]].loc[ALG]; M["repair"] = {k: g[k].to_dict() for k in g}
L = [r"Algorithm & Proportional, Eq.~(\ref{eq:repair}) & Equal shares & In index order\\", r"\midrule"] + [lab(a) + " & " + " & ".join(rf"\textbf{{{x:.2f}}}" if x == g.loc[a].min() else f"{x:.2f}" for x in g.loc[a]) + r"\\" for a in ALG]
w("tab_repair", "\n".join([r"\begin{table}[htbp]", r"\caption{Mean cost in \$/h for the 40-unit system with three repair rules, $2\times10^5$ evaluations, 31 runs. Bold: smallest value of the row}\label{tab:repair}", r"\tabfont\setlength{\tabcolsep}{7pt}", r"\begin{tabular}{@{}lccc@{}}", r"\toprule", *L, r"\botrule", r"\end{tabular}", r"\end{table}", ""]))
# ---------------------------------------------------------------- run time
t = pd.read_csv(R + "/timing.csv").groupby(["F", "alg"]).seconds.median().unstack(); T = t.median(); TS = t.sum(); ov = t.sub(t["EVALONLY"], axis=0).median(); M["time"] = dict(median=T.to_dict(), overhead=ov.to_dict(), total=TS.to_dict())
L = [" & " + " & ".join(map(lab, ALG)) + r"\\", r"\midrule", "Median run time & " + " & ".join(f"{T[a]:.2f}" for a in ALG) + r"\\", "Median without evaluations & " + " & ".join(f"{ov[a]:.2f}" for a in ALG) + r"\\", "Sum over 29 functions & " + " & ".join(f"{TS[a]:.1f}" for a in ALG) + r"\\"]
w("tab_time", box(L, "@{}l" + "c" * NC + "@{}", r"Run time in seconds for one run on CEC2017, $D=30$, $3\times10^5$ evaluations: median over 29 functions (median of 3 runs each, one process on an Intel Xeon processor), the same after the time of $3\times10^5$ bare function evaluations is subtracted, and the sum over the functions", "tab:time", 4))
# ---------------------------------------------------------------- parallel evaluation: measured scaling and bound from the population size
d = pd.read_csv(R + "/parallel.csv"); m = d.groupby(["directions", "threads"]).seconds.median().unstack(); th = list(m.columns); M["par"] = {str(k): {str(n): m.loc[k, n] for n in th} for k in m.index}
L = ["Wind directions & " + " & ".join(["Time, 1 thread"] + [f"Time, {n} threads & Speed-up" for n in th[1:]]) + r"\\", r"\midrule"] + [f"{k} & {m.loc[k, 1]:.2f} & " + " & ".join(f"{m.loc[k, n]:.2f} & {m.loc[k, 1] / m.loc[k, n]:.2f}" for n in th[1:]) + r"\\" for k in m.index]
w("tab_par", "\n".join([r"\begin{table}[htbp]", r"\caption{Measured run time of FROA-v2 on the wind-farm problem: median of 10 runs in seconds}\label{tab:par}", r"\tabfont", r"\begin{tabular}{@{}l" + "c" * (2 * len(th) - 1) + "@{}}", r"\toprule", *L, r"\botrule", r"\end{tabular}", r"\end{table}", ""]))
pop = json.load(open(R + "/popsize.json")); PP = [4, 8, 16, 32, 64, 128]; M["bound"] = {}; L = [r"Problem & " + " & ".join(f"$P={p}$" for p in PP) + r"\\", r"\midrule"]
for k, nm in (("wind", "Wind farm, $N_0=1280$"), ("cec", "CEC2017 F5, $N_0=600$")):
    b = [float(np.median([sum(z) / sum(-(-n // p) for n in z) for z in pop[k]])) for p in PP]; small = [float(np.median([sum(n for n in z if n < p) / sum(z) for z in pop[k]])) for p in PP]; its = [float(np.median([np.mean(np.array(z) < p) for z in pop[k]])) for p in PP]
    M["bound"][k] = dict(speedup=dict(zip(map(str, PP), b)), fe_share_below=dict(zip(map(str, PP), small)), it_share_below=dict(zip(map(str, PP), its)), iters=float(np.median([len(z) for z in pop[k]])))
    L += [f"{nm} & " + " & ".join(f"{x:.1f} ({100 * x / p:.0f}\\%)" for x, p in zip(b, PP)) + r"\\"]
w("tab_bound", "\n".join([r"\begin{table}[htbp]", r"\caption{Upper bound of the speed-up, Eq.~(\ref{eq:bound}), and of the parallel efficiency (in parentheses) on $P$ cores, computed from the recorded population sizes (median of 31 runs)}\label{tab:bound}", r"\tabfont\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}l" + "c" * len(PP) + "@{}}", r"\toprule", *L, r"\botrule", r"\end{tabular}", r"\end{table}", ""]))
json.dump(M, open(R + "/numbers.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
for k in NAME: print(k, {lab(a): round(x, 2) for a, x in sorted(M[k]["rank"].items(), key=lambda t: t[1])}, "p=%.1e" % M[k]["p"]); print("   tally", M[k]["tally"]); print("   pH", {a: "%.2g" % x for a, x in M[k]["pH"].items()})
for k in ("tab_abl1", "tab_abl2"): print(k, {a: round(x, 2) for a, x in M[k]["rank"].items()}, M[k]["tally"], {a: "%.2g" % x for a, x in M[k]["pH"].items()})
print(json.dumps(M["ed"], default=float)[:3500]); print({d: (M["wind"][d]["demo"], M["wind"][d]["best"], M["wind"][d]["nbest"], M["wind"][d]["pH"]) for d in (1, 16)}); print({k: M[k] for k in ("repair", "repair_check", "time", "par", "bound")})
