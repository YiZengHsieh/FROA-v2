#!/usr/bin/env python3
"""Run the experiments. usage: run_all.py [group ...]. Each group writes results/<group>.csv.gz; a group whose file exists is skipped."""
import gzip, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = 31
OLD = "FROA,AMPO,HFPSO,PSO,WOA,DE,SHADE,LSHADE"      # FROA is the first version of the algorithm (FROA-v1 in the paper)
ALL = "v2," + OLD
ABL1 = "FROA,noTurn,noElite,noImmune,noTV,rand,thr25,thr75"   # diagnosis of FROA-v1
ABL2 = "v2,v2:rnd=0,v2:eliteMode=0,v2:fuse=0:ad=0,v2:fuse=1:ad=0,v2:ad=0,v2:phi=0,v2:delta=0,v2:reduce=0"   # ablation of FROA-v2
F17 = [f for f in range(1, 31) if f != 2]          # F2 was withdrawn from CEC2017
def job(suite, F, D, fe, algs, yr=17): return (suite, F, D, fe, algs, yr)
CL = lambda a: [job(s, F, 30, 20000 if F <= 5 else 300000, a) for s in ("classic", "shifted") for F in range(1, 18)]
GROUPS = {
    "classic": CL(OLD), "v2_classic": CL("v2"),
    "cec22": [job("cec", F, 10, 200000, OLD, 22) for F in range(1, 13)], "v2_cec22": [job("cec", F, 10, 200000, "v2", 22) for F in range(1, 13)],
    "cec17d10": [job("cec", F, 10, 100000, OLD) for F in F17], "v2_cec17d10": [job("cec", F, 10, 100000, "v2") for F in F17],
    "ablation": [job("cec", F, 10, 100000, ABL1) for F in F17],
    "ed": [job(s, 1, 0, 200000, ALL) for s in ("ed3r", "ed40r")],
    "wind": [job("wind", d, 64, 50000, ALL) for d in (1, 16)],
    "v2_cec17d30": [job("cec", F, 30, 300000, "v2") for F in reversed(F17)],
    "cec17d30": [job("cec", F, 30, 300000, OLD) for F in reversed(F17)],
    "ablation2": [job("cec", F, 10, 200000, ABL2, 22) for F in range(1, 13)] + [job("shifted", F, 30, 20000 if F <= 5 else 300000, ABL2) for F in range(1, 18)],
    "cec22d20": [job("cec", F, 20, 1000000, ALL, 22) for F in reversed(range(1, 13))],
}
NEW = "jSO,NLSHADERSP"        # two stronger baselines, built into the *x programs; yr 170 and 220 select these programs
GROUPS.update({
    "new_classic": [job(*j[:4], NEW, 170) for j in CL(NEW)],
    "new_cec22": [job("cec", F, 10, 200000, NEW, 220) for F in range(1, 13)], "new_cec17d10": [job("cec", F, 10, 100000, NEW, 170) for F in F17],
    "new_app": [job(s, 1, 0, 200000, NEW, 170) for s in ("ed3r", "ed40r")] + [job("wind", d, 64, 50000, NEW, 170) for d in (1, 16)],
    "repair": [job(s, 1, 0, 200000, ALL + "," + NEW, 170) for s in ("ed40qr", "ed40sr")],      # two alternative repair rules
    "new_cec17d30": [job("cec", F, 30, 300000, NEW, 170) for F in reversed(F17)],
    "new_cec22d20": [job("cec", F, 20, 1000000, NEW, 220) for F in reversed(range(1, 13))],
})
def run(j):
    s, F, D, fe, algs, yr = j
    x = "x" if yr > 100 else ""; yr = yr // 10 if yr > 100 else yr
    p = subprocess.run([f"{ROOT}/bench{yr}{x}", s, str(F), str(D), str(fe), str(RUNS), algs], cwd=f"{ROOT}/third_party/cec20{yr}", capture_output=True, text=True)
    if p.returncode or p.stderr: raise RuntimeError(p.stderr)
    return p.stdout
if __name__ == "__main__":
    for g in sys.argv[1:] or list(GROUPS):
        out = f"{ROOT}/results/{g}.csv.gz"
        if os.path.exists(out): continue
        t = time.time()
        with ThreadPoolExecutor(os.cpu_count()) as ex: txt = "".join(ex.map(run, GROUPS[g]))
        with gzip.open(out + ".tmp", "wt") as f: f.write("suite,F,D,alg,run,err,fe,sec,trace\n" + txt)
        os.replace(out + ".tmp", out); print(g, "done in %.0f s" % (time.time() - t), flush=True)
