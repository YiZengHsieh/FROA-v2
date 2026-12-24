// Optimizers used in the FROA study. All share one evaluation counter, so every
// algorithm stops after exactly the same number of objective evaluations (FEs).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <vector>
typedef std::vector<double> Vec;
static const double INF = std::numeric_limits<double>::infinity();

struct Rng {  // xoshiro256**
  uint64_t s[4];
  static uint64_t sm(uint64_t &x) { uint64_t z = (x += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
  explicit Rng(uint64_t seed) { for (auto &v : s) v = sm(seed); }
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  uint64_t next() { uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
  double u() { return (next() >> 11) * 0x1.0p-53; }
  double u(double a, double b) { return a + (b - a) * u(); }
  int i(int n) { return (int)(u() * n); }
  double n(double m = 0, double sd = 1) { double a = u(), b = u(); if (a < 1e-300) a = 1e-300; return m + sd * std::sqrt(-2 * std::log(a)) * std::cos(2 * M_PI * b); }
  double c(double m, double g) { return m + g * std::tan(M_PI * (u() - 0.5)); }
};

struct Problem { int D; Vec lb, ub; std::function<double(const double *)> f; };

struct Eval {  // counts FEs, keeps the best point and a convergence trace
  Problem &p; long maxFE, fe = 0; double best = INF; Vec bx; std::vector<double> trace; int nT; int nextT = 0;
  Eval(Problem &p_, long m, int nt = 100) : p(p_), maxFE(m), bx(p_.D), nT(nt) { trace.assign(nt, INF); }
  bool done() const { return fe >= maxFE; }
  double t() const { return (double)fe / maxFE; }
  double operator()(const Vec &x) {
    if (fe >= maxFE) return INF;            // no evaluation beyond the budget
    double v = p.f(x.data()); if (std::isnan(v)) v = INF; fe++;
    if (v < best) { best = v; bx = x; }
    while (nextT < nT && fe >= (long)((nextT + 1) * (double)maxFE / nT)) trace[nextT++] = best;
    return v;
  }
  void batch(const std::vector<Vec> &X, Vec &f) {   // evaluates a whole population; threads do not change the result
    int n = (int)std::min<long>(X.size(), maxFE - fe); f.assign(X.size(), INF);
#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
    for (int i = 0; i < n; i++) f[i] = p.f(X[i].data());
    for (int i = 0; i < n; i++) { if (std::isnan(f[i])) f[i] = INF; fe++; if (f[i] < best) { best = f[i]; bx = X[i]; } while (nextT < nT && fe >= (long)((nextT + 1) * (double)maxFE / nT)) trace[nextT++] = best; }
  }
  int threads = 1;
#ifdef EXT
  std::vector<int> *sizes = nullptr;   // optional log of the population size per iteration
#endif
};
static Vec rnd(Problem &p, Rng &r) { Vec x(p.D); for (int j = 0; j < p.D; j++) x[j] = r.u(p.lb[j], p.ub[j]); return x; }
static double clip(double v, double a, double b) { return v < a ? a : (v > b ? b : v); }

// ------------------------------------------------------------------ FROA
struct FroaOpt {
  int N0 = 1000, Nmin = 100;        // population size and immune-response floor
  double w0 = 0.5, dw = 0.5, c10 = 1, dc1 = 1, c20 = 0, dc2 = -1, c2hat = 0.8;
  double phi = 0.1, elite = 0.10, kill = 0.01, thr = 0.5;
  bool useElite = true, useImmune = true, useTV = true, randCoef = false, reinit = false, dispatch = false;
};
static void froa(Eval &E, Rng &r, FroaOpt o) {
  Problem &p = E.p; int D = p.D, N = o.N0; std::vector<Vec> x(N), v(N, Vec(D)), pb; Vec f(N), pf; Vec vm(D);
  for (int j = 0; j < D; j++) vm[j] = o.dispatch ? p.ub[j] / 10 : (p.ub[j] - p.lb[j]) / 2 / 10;  // |v| <= loc_limit/10
  for (int i = 0; i < N; i++) { x[i] = rnd(p, r); for (int j = 0; j < D; j++) v[i][j] = r.u(-vm[j], vm[j]); f[i] = E(x[i]); }
  pb = x; pf = f; std::vector<char> isE(N); std::vector<int> id;
  while (!E.done()) {
    double t = E.t(); double w = o.w0 - o.dw * t, c1 = o.c10 - o.dc1 * t, c2 = o.c20 - o.dc2 * t;
    if (!o.useTV) { w = o.w0 - o.dw * .5; c1 = o.c10 - o.dc1 * .5; c2 = o.c20 - o.dc2 * .5; }
    Vec g = E.bx; isE.assign(N, 0);
    if (o.useElite && t >= o.thr) {       // olfactory stage: nearest 10 % to the best position
      Vec d(N); id.resize(N); std::iota(id.begin(), id.end(), 0);
      for (int i = 0; i < N; i++) { double s = 0; for (int j = 0; j < D; j++) { double a = x[i][j] - g[j]; s += a * a; } d[i] = s; }
      int k = std::max(1, (int)(o.elite * N)); std::nth_element(id.begin(), id.begin() + k - 1, id.end(), [&](int a, int b) { return d[a] < d[b]; });
      for (int q = 0; q < k; q++) isE[id[q]] = 1;
    }
    for (int i = 0; i < N && !E.done(); i++) {
      if (r.u() < o.phi) for (int j = D - 1; j > 0; j--) std::swap(v[i][j], v[i][r.i(j + 1)]);  // Turn(): permute velocity, |v| unchanged
      for (int j = 0; j < D; j++) {
        double r1 = o.randCoef ? 2 * r.u() : 1, r2 = o.randCoef ? 2 * r.u() : 1, nv;
        if (isE[i]) nv = w * v[i][j] + o.c2hat * r2 * (g[j] - x[i][j]);
        else nv = w * v[i][j] + c1 * r1 * (pb[i][j] - x[i][j]) + c2 * r2 * (g[j] - x[i][j]);
        nv = clip(nv, -vm[j], vm[j]); v[i][j] = nv; double nx = x[i][j] + nv;
        if (o.reinit && (nx < p.lb[j] || nx > p.ub[j])) nx = r.u(p.lb[j], p.ub[j]);   // Eq. (12), dispatch only
        x[i][j] = clip(nx, p.lb[j], p.ub[j]);
      }
      f[i] = E(x[i]); if (f[i] < pf[i]) { pf[i] = f[i]; pb[i] = x[i]; }
    }
    if (o.useImmune && N > o.Nmin) {      // immune response: drop the worst 1 % each iteration
      int N2 = std::max(o.Nmin, std::min(N - 1, (int)std::floor(N * (1 - o.kill))));
      id.resize(N); std::iota(id.begin(), id.end(), 0); std::sort(id.begin(), id.end(), [&](int a, int b) { return f[a] < f[b]; }); id.resize(N2);
      std::vector<Vec> x2, v2, b2; Vec f2, q2; for (int k : id) { x2.push_back(x[k]); v2.push_back(v[k]); b2.push_back(pb[k]); f2.push_back(f[k]); q2.push_back(pf[k]); }
      x.swap(x2); v.swap(v2); pb.swap(b2); f.swap(f2); pf.swap(q2); N = N2;
    }
  }
}
// ------------------------------------------------------------------ FROA-v2 (synchronous; every operator can be switched off)
struct V2Opt {
  double N0 = 0 /* 0: max(40, 20 D) */, Nmin = 6, w1 = 0.9, w2 = 0.4, c1a = 2.0, c1b = 1.0, c2a = 1.0, c2b = 2.0, vmax = 0.2;
  double p = 0.1;        // elite share (by fitness of the best positions)
  double phi = 0.1;      // permutation probability of a stagnating particle
  double G = 5;          // iterations without improvement that count as stagnation
  double fuse = 0.5;     // probability of the fusion step
  double delta = 0.5;    // diversity threshold of the reduction (0: plain linear reduction)
  int rnd = 1, eliteMode = 1 /*1 fitness elites, 0 global best*/, reduce = 1, per = 1, fuseAll = 1, start = 0;
  double tau = 0;        // fusion starts at this progress
  double ft = 2;         // 2: differential fusion, 1: Gaussian fusion
  double ad = 1;         // adaptive choice between swarm move and fusion
  double F = 0.5, sF = 0.2; // scale of the differential fusion
};
static bool setV2(V2Opt &o, const std::string &k, double v) {
#define K(n) if (k == #n) { o.n = v; return true; }
  K(N0) K(Nmin) K(w1) K(w2) K(c1a) K(c1b) K(c2a) K(c2b) K(vmax) K(p) K(phi) K(G) K(fuse) K(delta) K(rnd) K(eliteMode) K(reduce) K(per) K(fuseAll) K(tau) K(ft) K(ad) K(F) K(sF)
#undef K
  return false;
}
static double diversity(const std::vector<Vec> &x, const Problem &p) {  // mean normalized standard deviation of the best positions
  int N = x.size(), D = p.D; double d = 0; for (int j = 0; j < D; j++) { double m = 0, q = 0; for (auto &a : x) m += a[j]; m /= N; for (auto &a : x) q += (a[j] - m) * (a[j] - m); d += std::sqrt(q / N) / (p.ub[j] - p.lb[j]); } return d / D;
}
static void froa2(Eval &E, Rng &r, V2Opt o) {
  Problem &p = E.p; int D = p.D; if (o.N0 <= 0) o.N0 = std::max(40, 20 * D); int N = (int)o.N0; std::vector<Vec> x(N), v(N, Vec(D)), pb; Vec pf(N); std::vector<int> st(N, 0), id(N);
  for (int i = 0; i < N; i++) { x[i] = rnd(p, r); for (int j = 0; j < D; j++) v[i][j] = o.vmax * (p.ub[j] - p.lb[j]) * r.u(-.5, .5); }
  E.batch(x, pf); pb = x; double d0 = diversity(pb, p); Vec f;
  static const double CRS[3] = {.1, .5, .9}; double pcr[3] = {1. / 3, 1. / 3, 1. / 3}, pfuse = o.fuse; std::vector<int> op, cr;
  while (!E.done()) {
    op.assign(N, 0); cr.assign(N, 0);
    double t = E.t(), w = o.w1 + (o.w2 - o.w1) * t, c1 = o.c1a + (o.c1b - o.c1a) * t, c2 = o.c2a + (o.c2b - o.c2a) * t;
    id.resize(N); std::iota(id.begin(), id.end(), 0); std::sort(id.begin(), id.end(), [&](int a, int b) { return pf[a] < pf[b]; });
    int ne = std::max(2, (int)std::round(o.p * N)); std::vector<char> isE(N, 0); for (int q = 0; q < ne; q++) isE[id[q]] = 1;
    for (int i = 0; i < N; i++) {
      int e = o.eliteMode ? id[r.i(ne)] : id[0];
      op[i] = 0; cr[i] = 0;
      if ((isE[i] || o.fuseAll) && t >= o.tau && r.u() < pfuse) {        // fusion: recombination of best positions
        op[i] = 1; for (int tr = 0; e == i && tr < 20; tr++) e = id[r.i(ne)];
        if (o.ft == 2) { int a, b; do a = r.i(N); while (a == i); do b = r.i(N); while (b == i || b == a);
          double z = r.u(), F; int k = 0; while (k < 2 && z > pcr[k]) z -= pcr[k++]; cr[i] = k; do F = r.c(o.F, o.sF); while (F <= 0); F = std::min(F, 1.); int jr = r.i(D);
          for (int j = 0; j < D; j++) { double y = pb[i][j]; if (j == jr || r.u() < CRS[k]) y += F * (pb[e][j] - pb[i][j]) + F * (pb[a][j] - pb[b][j]); y = y < p.lb[j] ? .5 * (p.lb[j] + pb[i][j]) : (y > p.ub[j] ? .5 * (p.ub[j] + pb[i][j]) : y); double m = o.vmax * (p.ub[j] - p.lb[j]); v[i][j] = clip(y - x[i][j], -m, m); x[i][j] = y; }
        } else for (int j = 0; j < D; j++) { double y = r.n(.5 * (pb[i][j] + pb[e][j]), std::fabs(pb[i][j] - pb[e][j])); if (r.u() < .5) y = pb[i][j]; y = y < p.lb[j] ? .5 * (p.lb[j] + pb[i][j]) : (y > p.ub[j] ? .5 * (p.ub[j] + pb[i][j]) : y); double m = o.vmax * (p.ub[j] - p.lb[j]); v[i][j] = clip(y - x[i][j], -m, m); x[i][j] = y; }
        continue;
      }
      if (st[i] >= o.G && r.u() < o.phi) for (int j = D - 1; j > 0; j--) { int q = r.i(j + 1); double a = v[i][j] / (p.ub[j] - p.lb[j]), b = v[i][q] / (p.ub[q] - p.lb[q]); v[i][j] = b * (p.ub[j] - p.lb[j]); v[i][q] = a * (p.ub[q] - p.lb[q]); }
      for (int j = 0; j < D; j++) { double r1 = o.rnd ? r.u() : .5, r2 = o.rnd ? r.u() : .5, m = o.vmax * (p.ub[j] - p.lb[j]);
        v[i][j] = clip(w * v[i][j] + c1 * r1 * (pb[i][j] - x[i][j]) + c2 * r2 * (pb[e][j] - x[i][j]), -m, m); double y = x[i][j] + v[i][j];
        if (y < p.lb[j]) { y = .5 * (p.lb[j] + x[i][j]); v[i][j] = 0; } else if (y > p.ub[j]) { y = .5 * (p.ub[j] + x[i][j]); v[i][j] = 0; } x[i][j] = y; }
    }
#ifdef EXT
    if (E.sizes) E.sizes->push_back(N);
#endif
    E.batch(x, f); double n[2] = {0, 0}, g[2] = {0, 0}, nc[3] = {0, 0, 0}, gc[3] = {0, 0, 0};
    for (int i = 0; i < N; i++) { bool ok = f[i] < pf[i]; n[op[i]]++; g[op[i]] += ok; if (op[i]) { nc[cr[i]]++; gc[cr[i]] += ok; } if (ok) { pf[i] = f[i]; pb[i] = x[i]; st[i] = 0; } else st[i]++; }
    if (o.ad > 0) {   // success-based probabilities, learning rate 0.1, floor 0.1
      double a = (g[1] + .01) / (n[1] + .1), b = (g[0] + .01) / (n[0] + .1); pfuse = clip(.9 * pfuse + .1 * a / (a + b), .1, .9);
      double q[3], S = 0; for (int k = 0; k < 3; k++) S += q[k] = (gc[k] + .01) / (nc[k] + .1); double Z = 0; for (int k = 0; k < 3; k++) Z += pcr[k] = std::max(.1, .9 * pcr[k] + .1 * q[k] / S); for (double &k : pcr) k /= Z; }
    if (o.reduce) { double t2 = E.t(); int T = std::max((int)o.Nmin, (int)std::round(o.N0 + (o.Nmin - o.N0) * t2));
      if (N > T && (o.delta <= 0 || diversity(pb, p) >= o.delta * d0 * (1 - t2) || t2 > .9)) {   // reduce only while the swarm is diverse enough
        id.resize(N); std::iota(id.begin(), id.end(), 0); std::sort(id.begin(), id.end(), [&](int a, int b) { return pf[a] < pf[b]; }); id.resize(T);
        std::vector<Vec> a, b, c; Vec q; std::vector<int> s2; for (int k : id) { a.push_back(x[k]); b.push_back(v[k]); c.push_back(pb[k]); q.push_back(pf[k]); s2.push_back(st[k]); } x.swap(a); v.swap(b); pb.swap(c); pf.swap(q); st.swap(s2); N = T; } }
  }
}
// ------------------------------------------------------------------ PSO (Shi and Eberhart, linearly decreasing inertia)
static void pso(Eval &E, Rng &r) {
  Problem &p = E.p; int D = p.D, N = 50; std::vector<Vec> x(N), v(N, Vec(D)), pb; Vec pf(N);
  for (int i = 0; i < N; i++) { x[i] = rnd(p, r); for (int j = 0; j < D; j++) v[i][j] = .1 * (p.ub[j] - p.lb[j]) * r.u(-1, 1); pf[i] = E(x[i]); } pb = x;
  while (!E.done()) { double w = .9 - .5 * E.t(); Vec g = E.bx;
    for (int i = 0; i < N && !E.done(); i++) { for (int j = 0; j < D; j++) { double m = .1 * (p.ub[j] - p.lb[j]);
        v[i][j] = clip(w * v[i][j] + 2 * r.u() * (pb[i][j] - x[i][j]) + 2 * r.u() * (g[j] - x[i][j]), -m, m); x[i][j] = clip(x[i][j] + v[i][j], p.lb[j], p.ub[j]); }
      double f = E(x[i]); if (f < pf[i]) { pf[i] = f; pb[i] = x[i]; } } }
}
// ------------------------------------------------------------------ HFPSO (Aydilek 2018)
static void hfpso(Eval &E, Rng &r) {
  Problem &p = E.p; int D = p.D, N = 30; std::vector<Vec> x(N), v(N, Vec(D)), pb; Vec pf(N), f(N); double diag = 0;
  for (int j = 0; j < D; j++) diag += (p.ub[j] - p.lb[j]) * (p.ub[j] - p.lb[j]); diag = std::sqrt(diag);
  for (int i = 0; i < N; i++) { x[i] = rnd(p, r); for (int j = 0; j < D; j++) v[i][j] = .1 * (p.ub[j] - p.lb[j]) * r.u(-1, 1); f[i] = pf[i] = E(x[i]); } pb = x;
  std::vector<double> gh; gh.push_back(E.best); int it = 1;
  while (!E.done()) { double w = .9 - .4 * E.t(); Vec g = E.bx; double old = it > 2 ? gh[it - 3] : -INF;
    for (int i = 0; i < N && !E.done(); i++) {
      if (it > 2 && f[i] <= old) { double s = 0; for (int j = 0; j < D; j++) s += (x[i][j] - g[j]) * (x[i][j] - g[j]); double R = std::sqrt(s) / diag, B = 2 * std::exp(-R * R);
        for (int j = 0; j < D; j++) { double o = x[i][j], m = .1 * (p.ub[j] - p.lb[j]); v[i][j] = clip(B * (o - g[j]) + .2 * (r.u() - .5), -m, m); x[i][j] = clip(o + v[i][j], p.lb[j], p.ub[j]); }
      } else for (int j = 0; j < D; j++) { double m = .1 * (p.ub[j] - p.lb[j]); v[i][j] = clip(w * v[i][j] + 1.49445 * r.u() * (pb[i][j] - x[i][j]) + 1.49445 * r.u() * (g[j] - x[i][j]), -m, m); x[i][j] = clip(x[i][j] + v[i][j], p.lb[j], p.ub[j]); }
      f[i] = E(x[i]); if (f[i] < pf[i]) { pf[i] = f[i]; pb[i] = x[i]; } }
    gh.push_back(E.best); it++; }
}
// ------------------------------------------------------------------ WOA (Mirjalili and Lewis 2016)
static void woa(Eval &E, Rng &r) {
  Problem &p = E.p; int D = p.D, N = 30; std::vector<Vec> x(N); for (auto &q : x) { q = rnd(p, r); E(q); }
  while (!E.done()) { double t = E.t(), a = 2 - 2 * t, a2 = -1 - t; Vec g = E.bx;
    for (int i = 0; i < N && !E.done(); i++) { double A = 2 * a * r.u() - a, C = 2 * r.u(), l = (a2 - 1) * r.u() + 1, pr = r.u(); 
      for (int j = 0; j < D; j++) { double y;
        if (pr < .5) { if (std::fabs(A) >= 1) { double q = x[r.i(N)][j]; y = q - A * std::fabs(C * q - x[i][j]); } else y = g[j] - A * std::fabs(C * g[j] - x[i][j]); }
        else y = std::fabs(g[j] - x[i][j]) * std::exp(l) * std::cos(2 * M_PI * l) + g[j];
        x[i][j] = clip(y, p.lb[j], p.ub[j]); }
      E(x[i]); } }
}
// ------------------------------------------------------------------ DE/rand/1/bin
static void de(Eval &E, Rng &r) {
  Problem &p = E.p; int D = p.D, N = 100; std::vector<Vec> x(N); Vec f(N); for (int i = 0; i < N; i++) { x[i] = rnd(p, r); f[i] = E(x[i]); }
  while (!E.done()) { auto X = x; auto F = f;
    for (int i = 0; i < N && !E.done(); i++) { int a, b, c; do a = r.i(N); while (a == i); do b = r.i(N); while (b == i || b == a); do c = r.i(N); while (c == i || c == a || c == b);
      Vec u = X[i]; int jr = r.i(D); for (int j = 0; j < D; j++) if (j == jr || r.u() < .9) { double y = X[a][j] + .5 * (X[b][j] - X[c][j]); if (y < p.lb[j]) y = (p.lb[j] + X[i][j]) / 2; if (y > p.ub[j]) y = (p.ub[j] + X[i][j]) / 2; u[j] = y; }
      double fu = E(u); if (fu <= F[i]) { x[i] = u; f[i] = fu; } } }
}
// ------------------------------------------------------------------ SHADE (2013) and L-SHADE (2014)
static void shade(Eval &E, Rng &r, bool L) {
  Problem &p = E.p; int D = p.D, N = L ? 18 * D : 100, Ni = N, Nm = 4, H = L ? 6 : 100, k = 0; double arc = L ? 2.6 : 1.0;
  std::vector<Vec> x(N), A; Vec f(N), MF(H, .5), MC(H, .5); for (int i = 0; i < N; i++) { x[i] = rnd(p, r); f[i] = E(x[i]); }
  std::vector<int> id(N);
  while (!E.done()) { id.resize(N); std::iota(id.begin(), id.end(), 0); std::sort(id.begin(), id.end(), [&](int a, int b) { return f[a] < f[b]; });
    auto X = x; auto F0 = f; Vec SF, SC, dF;
    for (int i = 0; i < N && !E.done(); i++) { int h = r.i(H); double CR = MC[h] < 0 ? 0 : clip(r.n(MC[h], .1), 0, 1), F; do F = r.c(MF[h], .1); while (F <= 0); if (F > 1) F = 1;
      double pp = L ? .11 : r.u(2. / N, .2); int np = std::max(2, (int)std::round(pp * N)); int pb = id[r.i(std::min(np, N))], a, b; do a = r.i(N); while (a == i); int M = N + (int)A.size(); do b = r.i(M); while (b == i || b == a); const Vec &xb = b < N ? X[b] : A[b - N];
      Vec u = X[i]; int jr = r.i(D); for (int j = 0; j < D; j++) if (j == jr || r.u() < CR) { double y = X[i][j] + F * (X[pb][j] - X[i][j]) + F * (X[a][j] - xb[j]); if (y < p.lb[j]) y = (p.lb[j] + X[i][j]) / 2; if (y > p.ub[j]) y = (p.ub[j] + X[i][j]) / 2; u[j] = y; }
      double fu = E(u); if (fu < F0[i]) { A.push_back(X[i]); SF.push_back(F); SC.push_back(CR); dF.push_back(std::min(F0[i] - fu, 1e300)); } if (fu <= F0[i]) { x[i] = u; f[i] = fu; } }
    auto trim = [&](size_t m) { while (A.size() > m) { int q = r.i((int)A.size()); A[q].swap(A.back()); A.pop_back(); } };
    trim((size_t)std::round(arc * N));
    if (!SF.empty()) { double s = 0, a = 0, b = 0, c = 0, d = 0, m = 0; for (double q : dF) s += q; if (!(s > 0)) s = 1;
      for (size_t q = 0; q < SF.size(); q++) { double wq = dF[q] / s; a += wq * SF[q] * SF[q]; b += wq * SF[q]; c += wq * SC[q] * SC[q]; d += wq * SC[q]; m = std::max(m, SC[q]); }
      if (b > 0) MF[k] = a / b; if (L) MC[k] = (m == 0 || MC[k] < 0) ? -1 : c / d; else MC[k] = d; k = (k + 1) % H; }
    if (L) { int N2 = std::max(Nm, (int)std::round(Ni + (Nm - Ni) * E.t())); if (N2 < N) { id.resize(N); std::iota(id.begin(), id.end(), 0); std::sort(id.begin(), id.end(), [&](int a, int b) { return f[a] < f[b]; });
        std::vector<Vec> x2; Vec f2; for (int q = 0; q < N2; q++) { x2.push_back(x[id[q]]); f2.push_back(f[id[q]]); } x.swap(x2); f.swap(f2); N = N2; trim((size_t)std::round(arc * N)); } } }
}
// ------------------------------------------------------------------ AMPO (Li, Tam, Yeung 2021): port of the authors' MIT-licensed Python code
static void ampo(Eval &E, Rng &r) {
  Problem &p = E.p; int D = p.D, N = 50, n1 = (int)(N * .6), n2 = N - n1; const double W = .1, G = .9; enum { RS, LS, GS, LD };
  struct Ind { Vec x, gs; double sig = 0, f = INF; bool src = false; int ty = RS; };
  auto fresh = [&](Ind &q) { q.x = rnd(p, r); q.sig = r.u(.1, 1); q.gs.assign(D, 0); double z = r.u(); for (int j = 0; j < D; j++) q.gs[j] = (p.lb[j] + z * (p.ub[j] - p.lb[j])) / 10; q.f = INF; q.src = false; q.ty = RS; };
  std::vector<Ind> P(n1); for (auto &q : P) fresh(q); std::vector<Vec> X(n2); for (auto &q : X) q = rnd(p, r); Vec fX(n2, INF); bool first = true; double gf = INF; Vec gx(D); int lead = -1;
  while (!E.done()) { double t = E.t(); int bi = -1; for (int i = 0; i < n1; i++) { P[i].f = E(P[i].x); if (bi < 0 || P[i].f < P[bi].f) bi = i; }
    if (P[bi].f < gf) { for (auto &q : P) if (q.ty == LD) q.ty = LS; gf = P[bi].f; gx = P[bi].x; P[bi].src = true; P[bi].ty = LD; lead = bi; }
    std::vector<int> id(n1); std::iota(id.begin(), id.end(), 0); std::stable_sort(id.begin(), id.end(), [&](int a, int b) { return P[a].f > P[b].f; });
    std::vector<int> S, R; for (int i : id) (P[i].src ? S : R).push_back(i); size_t h = 0;
    for (int q = (int)S.size() - 1; q >= 0 && h < R.size(); q--) { Ind &s = P[S[q]]; Ind &c = P[R[h++]]; double pg = s.ty == GS ? 1. : .2; bool g = r.u() <= pg; c.src = true; c.ty = g ? GS : LS; if (!g) c.x = s.x; else for (int j = 0; j < D; j++) if (r.u() < .5) c.x[j] = s.x[j]; }
    if (first) { for (int i = 0; i < n2; i++) fX[i] = E(X[i]); first = false; }  // parents are cached (the original re-evaluates them)
    std::vector<Vec> U = X; for (int i = 0; i < n2; i++) { int a = r.i(n2), b = r.i(n2), c = r.i(n2); for (int j = 0; j < D; j++) { double y = X[a][j] + .5 * (X[b][j] - X[c][j]); if (y < p.lb[j] || y > p.ub[j]) y = r.u(p.lb[j], p.ub[j]); if (r.u() < .3) U[i][j] = y; } }
    int m = (int)(std::min_element(fX.begin(), fX.end()) - fX.begin()); double mf = fX[m]; Vec mx = X[m];
    for (int i = 0; i < n2; i++) { double fu = E(U[i]); if (!(fX[i] < fu)) { X[i] = U[i]; fX[i] = fu; } }
    if (r.u() <= .5 * t && mf < gf) { gf = mf; gx = mx; P[lead].x = mx; P[lead].f = mf; }
    for (auto &q : P) { if (!q.src) { q.x = rnd(p, r); continue; }
      if (q.ty == LS) { q.sig *= G; double z = r.n(0, q.sig); for (int j = 0; j < D; j++) q.x[j] = clip(q.x[j] + z * q.x[j], p.lb[j], p.ub[j]); }
      else if (q.ty == GS) { double z = r.u(); for (int j = 0; j < D; j++) { q.gs[j] = W * q.gs[j] + z * (gx[j] - q.x[j]); q.x[j] = clip(q.x[j] + q.gs[j], p.lb[j], p.ub[j]); } } }
    if ((int)S.size() == n1) { int k = (int)(S.size() * r.u(.1, .9)); for (int q = 0; q < k; q++) { Ind &c = P[S[q]]; int ty = c.ty; fresh(c); if (ty == LS) { c.ty = GS; c.src = true; } else if (ty == LD) c.ty = LD; } }
  }
}
#ifdef EXT   // built only into the *x programs, so that the other algorithms keep giving bit-identical results
// ------------------------------------------------------------------ jSO (Brest, Maucec, Boskovic 2017): port of the authors' C++ code
static void jso(Eval &E, Rng &r) {
  Problem &p = E.p; int D = p.D, N = (int)std::round(std::sqrt((double)D) * std::log((double)D) * 25), Ni = N, Nm = 4, H = 5, k = 0; size_t As = N; int pn = (int)std::round(N * .25);
  std::vector<Vec> x(N), A; Vec f(N), MF(H, .3), MC(H, .8); for (int i = 0; i < N; i++) { x[i] = rnd(p, r); f[i] = E(x[i]); }
  std::vector<int> id;
  while (!E.done()) { double t = E.t(); id.resize(N); std::iota(id.begin(), id.end(), 0); std::sort(id.begin(), id.end(), [&](int a, int b) { return f[a] < f[b]; });
    std::vector<Vec> U(N); Vec fu(N), Fv(N), Cv(N);
    for (int i = 0; i < N; i++) { int h = r.i(H); double mf = h == H - 1 ? .9 : MF[h], mc = h == H - 1 ? .9 : MC[h], CR = mc < 0 ? 0 : clip(r.n(mc, .1), 0, 1), F;
      if (t < .25 && CR < .7) CR = .7; if (t < .5 && CR < .6) CR = .6; do F = r.c(mf, .1); while (F <= 0); if (F > 1) F = 1; if (t < .6 && F > .7) F = .7;
      int pb; do pb = id[r.i(pn)]; while (t < .5 && pb == i); double Fw = F * (t < .2 ? .7 : t < .4 ? .8 : 1.2); int a, b, M = N + (int)A.size(); do a = r.i(N); while (a == i); do b = r.i(M); while (b == i || b == a); const Vec &xb = b < N ? x[b] : A[b - N];
      Vec u = x[i]; int jr = r.i(D); for (int j = 0; j < D; j++) if (r.u() < CR || j == jr) { double y = x[i][j] + Fw * (x[pb][j] - x[i][j]) + F * (x[a][j] - xb[j]); if (y < p.lb[j]) y = (p.lb[j] + x[i][j]) / 2; else if (y > p.ub[j]) y = (p.ub[j] + x[i][j]) / 2; u[j] = y; }
      U[i] = u; Fv[i] = F; Cv[i] = CR; }
    for (int i = 0; i < N; i++) fu[i] = E(U[i]);
    double s = 0, a = 0, b = 0, c = 0, d = 0; Vec SF, SC, dF;
    for (int i = 0; i < N; i++) { if (fu[i] < f[i]) { dF.push_back(std::min(f[i] - fu[i], 1e300)); SF.push_back(Fv[i]); SC.push_back(Cv[i]); if (A.size() < As) A.push_back(x[i]); else A[r.i((int)A.size())] = x[i]; } if (fu[i] <= f[i]) { x[i] = U[i]; f[i] = fu[i]; } }
    if (!SF.empty()) { for (double q : dF) s += q; for (size_t q = 0; q < SF.size(); q++) { double wq = dF[q] / s; a += wq * SF[q] * SF[q]; b += wq * SF[q]; c += wq * SC[q] * SC[q]; d += wq * SC[q]; }
      MF[k] = (a / b + MF[k]) / 2; MC[k] = ((d == 0 ? -1 : c / d) + MC[k]) / 2; k = (k + 1) % H; }
    int N2 = std::max(Nm, (int)std::round((Nm - Ni) * E.t() + Ni));
    if (N2 < N) { while (N > N2) { int w = (int)(std::max_element(f.begin(), f.end()) - f.begin()); x.erase(x.begin() + w); f.erase(f.begin() + w); N--; } As = N; if (A.size() > As) A.resize(As); pn = std::max(2, (int)std::round(N * .25 * (1 - .5 * E.t()))); } }
}
// ------------------------------------------------------------------ NL-SHADE-RSP (Stanovov, Akhmedova, Semenkin 2021): port of the authors' C++ code, including its
// use of one common F value per generation in the memory update. |f| replaces f in the relative improvement so that negative objectives are possible.
static void nlshadersp(Eval &E, Rng &r) {
  Problem &p = E.p; int D = p.D, N = 30 * D, Nx = N, Nm = 4, H = 20 * D, k = 0; size_t As = (size_t)(Nx * 2.1); double pa = .5; std::vector<Vec> x(N), A; Vec f(N), MF(H, .2), MC(H, .2);
  for (int i = 0; i < N; i++) { x[i] = rnd(p, r); f[i] = E(x[i]); } std::vector<int> id, rk;
  while (!E.done()) { id.resize(N); rk.resize(N); std::iota(id.begin(), id.end(), 0); std::sort(id.begin(), id.end(), [&](int a, int b) { return f[a] < f[b]; }); for (int i = 0; i < N; i++) rk[id[i]] = i;
    Vec cum(N); double S = 0; for (int i = 0; i < N; i++) cum[i] = S += std::exp(-(double)i / N); auto sel = [&]() { return id[std::min<int>(N - 1, (int)(std::upper_bound(cum.begin(), cum.end(), r.u() * S) - cum.begin()))]; };
    int ps = (int)std::max(2., N * (.2 * E.t() + .2)); bool ex = r.u() < .5; Vec Fg(N), Cg(N); double F = 0;
    for (int i = 0; i < N; i++) { int h = r.i(H); Cg[i] = clip(r.n(MC[h], .1), 0, 1); do F = r.c(MF[h], .1); while (F <= 0); Fg[i] = std::min(F, 1.); } std::sort(Cg.begin(), Cg.end());
    std::vector<Vec> U(N); Vec fu(N), SC, dF; std::vector<char> ua(N);
    for (int i = 0; i < N; i++) { int a = id[r.i(ps)], b = r.i(N), c; for (int q = 0; q < 25 && a == i; q++) a = id[r.i(ps)]; for (int q = 0; q < 25 && (b == i || b == a); q++) b = r.i(N); const Vec *xc;
      if (r.u() > pa || A.empty()) { c = sel(); for (int q = 0; q < 25 && (c == i || c == a || c == b); q++) c = sel(); xc = &x[c]; } else { xc = &A[r.i((int)A.size())]; ua[i] = 1; }
      double CR = Cg[rk[i]], cu = E.t() > .5 ? (E.t() - .5) * 2 : 0; Vec u = x[i]; auto don = [&](int j) { u[j] = x[i][j] + Fg[i] * (x[a][j] - x[i][j]) + Fg[i] * (x[b][j] - (*xc)[j]); };
      if (!ex) { int jr = r.i(D); for (int j = 0; j < D; j++) if (r.u() < cu || j == jr) don(j); } else { int s0 = r.i(D), L = s0 + 1; while (r.u() < CR && L < D) L++; for (int j = s0; j < L; j++) don(j); }
      for (int j = 0; j < D; j++) if (u[j] < p.lb[j] || u[j] > p.ub[j]) u[j] = r.u(p.lb[j], p.ub[j]);
      fu[i] = E(u); U[i].swap(u); if (fu[i] < f[i]) { SC.push_back(CR); dF.push_back(std::min(f[i] - fu[i], 1e300)); } }
    double sa = 0, sn = 0, na = 0; for (int i = 0; i < N; i++) if (fu[i] <= f[i] && fu[i] < INF) { double g = f[i] == fu[i] ? 0 : (f[i] - fu[i]) / std::max(std::fabs(f[i]), 1e-300); if (ua[i]) { sa += g; na++; } else sn += g;
        if (A.size() < As) A.push_back(x[i]); else A[r.i((int)A.size())] = x[i]; x[i] = U[i]; f[i] = fu[i]; }
    if (na > 0) { sa /= na; sn = N > na ? sn / (N - na) : 0; pa = sa == 0 ? .5 : clip(sa / (sa + sn), .1, .9); } else pa = .5;
    double t = E.t(); int N2 = std::min(Nx, std::max(Nm, (int)std::round((Nm - Nx) * std::pow(t, 1 - t) + Nx))); As = std::max<size_t>(Nm, (size_t)(N2 * 2.1)); if (A.size() > As) A.resize(As);
    while (N > N2) { int w = (int)(std::max_element(f.begin(), f.end()) - f.begin()); x.erase(x.begin() + w); f.erase(f.begin() + w); N--; }
    if (!SC.empty()) { double s = 0, c = 0, d = 0; for (double q : dF) s += q; for (size_t q = 0; q < SC.size(); q++) { c += dF[q] / s * SC[q] * SC[q]; d += dF[q] / s * SC[q]; } MC[k] = std::fabs(d) > 1e-6 ? c / d : .5; MF[k] = F > 1e-6 ? F : .5; k = (k + 1) % H; } else MF[k] = MC[k] = .5; }
}
// only evaluations of one point: measures the share of the run time that belongs to the objective function
static void evalonly(Eval &E, Rng &r) { Vec x = rnd(E.p, r); while (!E.done()) E(x); }
#endif
static bool runAlg(const std::string &a, Eval &E, Rng &r, bool dispatch = false) {
  FroaOpt o; o.reinit = o.dispatch = dispatch;
  if (a.rfind("v2", 0) == 0) { V2Opt q; size_t i = 2; while (i < a.size()) { size_t j = a.find(':', i + 1); if (j == std::string::npos) j = a.size(); std::string kv = a.substr(i + 1, j - i - 1); size_t k = kv.find('='); if (k == std::string::npos || !setV2(q, kv.substr(0, k), atof(kv.c_str() + k + 1))) return false; i = j; } froa2(E, r, q); }
  else if (a == "FROA") froa(E, r, o);
  else if (a == "FROAclip") { o.reinit = false; froa(E, r, o); }        // dispatch: clip to the limits like every other algorithm
  else if (a == "FROAcliprand") { o.reinit = false; o.randCoef = true; froa(E, r, o); }
  else if (a == "noTurn") { o.phi = 0; froa(E, r, o); }
  else if (a == "noElite") { o.useElite = false; froa(E, r, o); }
  else if (a == "noImmune") { o.useImmune = false; froa(E, r, o); }
  else if (a == "noTV") { o.useTV = false; froa(E, r, o); }
  else if (a == "rand") { o.randCoef = true; froa(E, r, o); }
  else if (a == "thr25") { o.thr = .25; froa(E, r, o); }
  else if (a == "thr75") { o.thr = .75; froa(E, r, o); }
  else if (a == "PSO") pso(E, r); else if (a == "HFPSO") hfpso(E, r); else if (a == "WOA") woa(E, r); else if (a == "DE") de(E, r);
  else if (a == "SHADE") shade(E, r, false); else if (a == "LSHADE") shade(E, r, true); else if (a == "AMPO") ampo(E, r);
#ifdef EXT
  else if (a == "jSO") jso(E, r); else if (a == "NLSHADERSP") nlshadersp(E, r); else if (a == "EVALONLY") evalonly(E, r);
#endif
  else return false;
  return true;
}
