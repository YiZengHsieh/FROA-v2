# FROA-v2: code and raw results

Companion code of the manuscript "FROA-v2: ablation-driven redesign of a particle swarm optimizer with differential
memory fusion for economic dispatch and wind-farm layout".

FROA-v1 is a re-implementation written from the equations of the original manuscript. It is **not** the authors' original program.

## Layout
- `src/optimizers.hpp` FROA-v2 (`v2`), FROA-v1 (`FROA`), their ablation switches, AMPO, HFPSO, PSO, WOA, DE, SHADE, L-SHADE, jSO, NL-SHADE-RSP; one shared evaluation counter
- `src/main.cpp` problems and command line; `src/wind.hpp` wake model and layout encoding; `src/dispatch_data.hpp`, `data/units40.json` generator data
- `scripts/run_all.py` all experiments; `scripts/timing.py` run time; `scripts/parallel.py` thread scaling and population sizes; `scripts/analyze.py` statistics and LaTeX tables; `scripts/figures.py` figures; `scripts/validate_cec.py` check of the CEC code against the package `minionpy`
- `results/*.csv.gz` every run: suite, F, D, algorithm, run, final error, evaluations, seconds, trace (best value at 5 %, 10 %, ..., 100 % of the budget; for dispatch and wind the final solution)
- `results/dev_sweep.json` the configurations of FROA-v2 compared on the development set (CEC2017, D = 10)
- `third_party/` official CEC2017 and CEC2022 function code and data

## Reproduce
```
make                               # g++ with C++17; see below for ARCH
python3 -m pip install numpy pandas scipy matplotlib
python3 scripts/run_all.py         # runs only groups missing in results/; delete a file to rerun it (several hours on 2 cores in total)
python3 scripts/timing.py 3        # run on an idle machine, one after the other
python3 scripts/parallel.py
python3 scripts/analyze.py         # tables -> ../latex/generated, numbers -> results/numbers.json
python3 scripts/figures.py         # figures -> ../latex/figures
```
Single run: `cd third_party/cec2017 && ../../bench17 cec 5 30 300000 3 v2,LSHADE`

The programs `bench17x` and `bench22x` additionally contain jSO, NL-SHADE-RSP, the alternative repair rules (`ed40qr`: equal shares, `ed40sr`: index order), and `EVALONLY`.

Seeds are fixed. With g++ 13 on a CPU with AVX-512, `make ARCH=icelake-server` reproduces the stored runs of `bench17` and `bench22` bit for bit, except some
competitor runs on CEC2017, which come from an earlier build of the same code. The runs of `bench17x` and `bench22x` (files `new_*`, `repair`, `timing`) were made with
`ARCH=sapphirerapids` (`rm bench17x bench22x && make ARCH=sapphirerapids bench17x bench22x`). With another CPU, compiler, or the default `ARCH=native`, single runs differ through floating-point
contraction, but not the statistics.

## Add strong-scaling results of a larger machine
```
make && python3 scripts/parallel.py 16 && python3 scripts/analyze.py
```
measures 1, 2, 4, 8, and 16 threads, stops if any result depends on the number of threads, and rewrites `../latex/generated/tab_par.tex`.
Then adapt the paragraph "Measurement" in `latex/sections/07_apps.tex`, the last sentences of that subsection, the limitations in `08_disc.tex`,
and the third point of the cover letter.

## Test your original FROA program under the same protocol
Add it as a function `static void original(Eval &E, Rng &r)` in `src/optimizers.hpp`, register it in `runAlg`, and add its
name to the algorithm list in `scripts/run_all.py`. Call `E(x)` for every evaluation; the counter stops at the budget.

## Third-party code
- `third_party/cec2017`: official CEC2017 functions, faster `pow` version by V. Stanovov, from https://github.com/P-N-Suganthan/CEC2017-BoundContrained
- `third_party/cec2022`: official CEC2022 functions, from https://github.com/P-N-Suganthan/2022-SO-BO (one Windows header removed)
- jSO was ported from the C++ code of J. Brest et al. and NL-SHADE-RSP from that of V. Stanovov et al., as distributed in https://github.com/P-N-Suganthan/CEC2017-BoundContrained and https://github.com/P-N-Suganthan/2021-SO-BCO
- AMPO was ported from https://github.com/rayzxli/AMPO (MIT License, Copyright (c) 2021 rayzxli); the notice is in `third_party/AMPO_LICENSE`
