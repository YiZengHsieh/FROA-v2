#!/usr/bin/env python3
"""Wall-clock time of one run on every CEC2017 function, D = 30, 3e5 evaluations, one process at a time. usage: timing.py [runs]. Run it on an idle machine."""
import os, subprocess, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = int(sys.argv[1]) if len(sys.argv) > 1 else 3; rows = []
ALGS = "EVALONLY,v2,FROA,AMPO,HFPSO,PSO,WOA,DE,SHADE,LSHADE,jSO,NLSHADERSP".split(",")
for r in range(R):
    for F in [f for f in range(1, 31) if f != 2]:
        for a in ALGS:   # interleaved, so that a slow phase of the machine meets all algorithms
            o = subprocess.run([ROOT + "/bench17x", "cec", str(F), "30", "300000", "1", a, str(r)], cwd=ROOT + "/third_party/cec2017", capture_output=True, text=True).stdout.split(",")
            rows.append((F, r, a, float(o[7])))
d = pd.DataFrame(rows, columns="F run alg seconds".split()); d.to_csv(ROOT + "/results/timing.csv", index=False)
m = d.groupby(["F", "alg"]).seconds.median().unstack()[ALGS]; print(m.median().round(3)); print(m.sum().round(2))
