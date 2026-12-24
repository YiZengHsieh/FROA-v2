#!/usr/bin/env python3
"""Compare the bundled official CEC code with the independent build in the PyPI package minionpy (pip install minionpy)."""
import os, subprocess
import numpy as np, minionpy as mpy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); rng = np.random.default_rng(0)
B22 = [300, 400, 600, 800, 900, 1800, 2000, 2200, 2300, 2400, 2600, 2700]
for yr, D, Fs in ((17, 10, range(1, 31)), (17, 30, range(1, 31)), (22, 10, range(1, 13))):
    worst = 0
    for F in Fs:
        if yr == 17 and F == 2: continue
        X = rng.uniform(-100, 100, (20, D))
        q = subprocess.run([f"{ROOT}/bench{yr}", "cec", str(F), str(D), "1", "1", "EVAL"], cwd=f"{ROOT}/third_party/cec20{yr}", input="\n".join(" ".join("%.17g" % t for t in x) for x in X), capture_output=True, text=True)
        a = np.array(q.stdout.split(), float) + (100 * F if yr == 17 else B22[F - 1])
        m = np.array((mpy.CEC2017Functions if yr == 17 else mpy.CEC2022Functions)(function_number=F, dimension=D)(X)); worst = max(worst, np.max(np.abs(a - m) / np.abs(m)))
    print(f"CEC20{yr} D={D}: largest relative difference {worst:.1e}")
