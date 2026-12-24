#!/usr/bin/env python3
"""Strong scaling of FROA-v2 on the wind-farm problem. usage: parallel.py [max_threads]. Run it on an idle machine.

Threads: 1, 2, 4, ... up to max_threads (default: number of CPUs). To add the scaling results of a larger machine to the paper:
    make && python3 scripts/parallel.py 16 && python3 scripts/analyze.py
which rewrites ../latex/generated/tab_par.tex; then adapt the text around the table (number of cores, speed-up values).
Also stored: the population size in every iteration (results/popsize.json), from which analyze.py computes the efficiency bound."""
import json, os, subprocess, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count(); rows = []
th = [1]
while th[-1] * 2 <= T: th.append(th[-1] * 2)
for dirs in (16, 72, 360):
    for rep in range(10):
        for n in th:
            o = subprocess.run([ROOT + "/bench_omp", "wind", str(dirs), "64", "50000", "1", "v2", str(rep)], env=dict(os.environ, THREADS=str(n), OMP_PROC_BIND="true"), capture_output=True, text=True).stdout.strip().split(",")
            rows.append((dirs, rep, n, float(o[7]), o[5], 50000))
d = pd.DataFrame(rows, columns="directions run threads seconds best fe".split())
assert (d.groupby(["directions", "run"]).best.nunique() == 1).all(), "results depend on the number of threads"
d.to_csv(ROOT + "/results/parallel.csv", index=False)
m = d.groupby(["directions", "threads"]).seconds.median().unstack(); print(m); print((m[1].values[:, None] / m).round(2))
pop = {}
for key, cwd, args in (("wind", "", ["wind", "16", "64", "50000"]), ("cec", "/third_party/cec2017", ["cec", "5", "30", "300000"])):
    o = subprocess.run([ROOT + "/bench17x", *args, "31", "v2"], cwd=ROOT + cwd, env=dict(os.environ, POPLOG="1"), capture_output=True, text=True).stdout
    pop[key] = [[int(x) for x in l.split()] for l in o.strip().split("\n")]
json.dump(pop, open(ROOT + "/results/popsize.json", "w"))
