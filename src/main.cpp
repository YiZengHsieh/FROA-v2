// usage: bench SUITE FUNC DIM MAXFE RUNS ALG[,ALG...]   (CSV on stdout)
// SUITE: classic | shifted | cec (2017 or 2022, by build) | ed3 | ed40listed | ed40std (penalty) | ed3r | ed40r (repair) | ed40qr | ed40sr (alternative repair rules) | wind (FUNC = number of wind directions)
// environment: THREADS=n evaluates FROA-v2 populations with n OpenMP threads
#include "optimizers.hpp"
#include "dispatch_data.hpp"
#include "wind.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>
double *OShift, *M, *y, *z, *x_bound; int ini_flag = 0, n_flag, func_flag, *SS;
#ifdef CEC22
#include "cec22_test_func.cpp"
#define CECF cec22_test_func
static const double BIAS[] = {0, 300, 400, 600, 800, 900, 1800, 2000, 2200, 2300, 2400, 2600, 2700};
#else
#include "cec17_test_fast_pow.cpp"
#define CECF cec17_test_func
#endif
static double classic(int k, const double *x, int n, Rng &nr) {
  double s = 0, q = 1, t = 0; double X = x[0], Y = n > 1 ? x[1] : 0;
  switch (k) {
    case 1: return fabs(X * X + Y * Y + X * Y) + fabs(sin(X)) + fabs(cos(Y)) - 1;
    case 2: return sin(X) * exp(pow(1 - cos(Y), 2)) + cos(Y) * exp(pow(1 - sin(X), 2)) + (X - Y) * (X - Y) + 106.764536749;
    case 3: return -cos(X) * cos(Y) * exp(-(X - M_PI) * (X - M_PI) - (Y - M_PI) * (Y - M_PI)) + 1;
    case 4: return X * X + Y * Y + 25 * (sin(X) * sin(X) + sin(Y) * sin(Y));
    case 5: return pow(X * X + Y - 11, 2) + pow(X + Y * Y - 7, 2);
    case 6: for (int i = 0; i < n; i++) s += x[i] * x[i]; return s;
    case 7: for (int i = 0; i < n; i++) { t += x[i]; s += t * t; } return s;
    case 8: for (int i = 0; i < n; i++) s += fabs(x[i]); return s;
    case 9: for (int i = 0; i < n; i++) s = std::max(s, fabs(x[i])); return s;
    case 10: for (int i = 0; i < n; i++) { s += fabs(x[i]); q *= fabs(x[i]); } return s + q;
    case 11: for (int i = 0; i < n; i++) { s += x[i] * x[i]; t += cos(2 * M_PI * x[i]); } return -20 * exp(-0.2 * sqrt(s / n)) - exp(t / n) + 20 + M_E;
    case 12: for (int i = 0; i < n; i++) s += fabs(x[i] * sin(x[i]) + .1 * x[i]); return s;
    case 13: for (int i = 0; i < n; i++) if (x[i] != 0) s += pow(x[i], 6) * (2 + sin(1 / x[i])); return s;
    case 14: for (int i = 0; i < n; i++) { s += x[i] * x[i]; q *= cos(x[i] / sqrt(i + 1.)); } return 1 + s / 4000 - q;
    case 15: for (int i = 0; i < n; i++) s += (i + 1) * x[i] * x[i] * x[i] * x[i]; return s + nr.u();
    case 16: for (int i = 0; i < n; i++) s += x[i] * x[i] - 10 * cos(2 * M_PI * x[i]); return s + 10 * n;
    case 17: for (int i = 0; i < n; i++) s += x[i] * x[i]; s = sqrt(s); return 1 - cos(2 * M_PI * s) + .1 * s;
  } return NAN;
}
static const double HALF[] = {0, 500, 2 * M_PI, 100, 5, 6, 5.12, 100, 100, 100, 100, 35, 10, 1, 100, 1.28, 5.12, 100};
static double cost(const Unit &u, double P) { return u.a * P * P + u.b * P + u.c + fabs(u.e * sin(u.f * (u.lo - P))); }
// Power-balance repair: clip to the limits, then spread the mismatch over all units in proportion to their remaining slack.
static void repair(const Unit *U, int n, double dem, const double *x, double *y) {
  double q = 0, S = 0; for (int j = 0; j < n; j++) { y[j] = x[j] < U[j].lo ? U[j].lo : (x[j] > U[j].hi ? U[j].hi : x[j]); q += y[j]; } double d = dem - q;
  for (int j = 0; j < n; j++) S += d > 0 ? U[j].hi - y[j] : y[j] - U[j].lo;
  if (S > 0) for (int j = 0; j < n; j++) y[j] += d * (d > 0 ? U[j].hi - y[j] : y[j] - U[j].lo) / S;
}
#ifdef EXT
// Alternative rules, used only to test the influence of the repair rule. Equal: equal shares for all units with slack, repeated until balanced. Sequential: units take the mismatch one after the other in index order.
static void repairEqual(const Unit *U, int n, double dem, const double *x, double *y) {
  double d = dem; for (int j = 0; j < n; j++) { y[j] = x[j] < U[j].lo ? U[j].lo : (x[j] > U[j].hi ? U[j].hi : x[j]); d -= y[j]; }
  for (int it = 0; it < 2 * n && fabs(d) > 1e-9; it++) { int m = 0; for (int j = 0; j < n; j++) m += d > 0 ? y[j] < U[j].hi : y[j] > U[j].lo; if (!m) return; double q = d / m; for (int j = 0; j < n; j++) { if (!(q > 0 ? y[j] < U[j].hi : y[j] > U[j].lo)) continue; double z = clip(y[j] + q, U[j].lo, U[j].hi); d -= z - y[j]; y[j] = z; } }
}
static void repairSeq(const Unit *U, int n, double dem, const double *x, double *y) {
  double d = dem; for (int j = 0; j < n; j++) { y[j] = x[j] < U[j].lo ? U[j].lo : (x[j] > U[j].hi ? U[j].hi : x[j]); d -= y[j]; }
  for (int j = 0; j < n && d != 0; j++) { double z = clip(y[j] + d, U[j].lo, U[j].hi); d -= z - y[j]; y[j] = z; }
}
typedef void (*Rep)(const Unit *, int, double, const double *, double *);
#else
#define rep repair
#endif
int main(int c, char **v) {
  std::string S = v[1]; int F = atoi(v[2]), D = atoi(v[3]); long B = atol(v[4]); int R = atoi(v[5]); std::stringstream al(v[6]); std::string a; int r0 = c > 7 ? atoi(v[7]) : 0;
  Problem p; Rng noise(777); Vec sh; const Unit *U = 0; double dem = 0;
#ifdef EXT
  Rep rep = S == "ed40qr" ? repairEqual : S == "ed40sr" ? repairSeq : repair;
#endif
  if (S == "classic" || S == "shifted") { if (F <= 5) D = 2; p.D = D; p.lb.assign(D, -HALF[F]); p.ub.assign(D, HALF[F]); sh.assign(D, 0);
    if (S == "shifted") { Rng q(20261223 + F); for (auto &s : sh) s = q.u(-.8, .8) * HALF[F]; }
    p.f = [&](const double *x) { double b[64]; for (int j = 0; j < D; j++) b[j] = x[j] - sh[j]; return classic(F, b, D, noise); };
  } else if (S == "cec") { p.D = D; p.lb.assign(D, -100); p.ub.assign(D, 100);
#ifdef CEC22
    double bias = BIAS[F];
#else
    double bias = 100. * F;
#endif
    p.f = [&, bias](const double *x) { double f; CECF((double *)x, &f, D, 1, F); return f - bias; };
  } else if (S == "wind") { p.D = D = Wind::C; p.lb.assign(D, 0); p.ub.assign(D, 1); auto wf = std::make_shared<Wind>(F, 10.0); p.f = [wf](const double *x) { return (*wf)(x); };
  } else if (S == "ed3r" || S == "ed40r"
#ifdef EXT
    || S == "ed40qr" || S == "ed40sr"
#endif
    ) { if (S == "ed3r") { U = ED3; D = 3; dem = 850; } else { U = ED40STD; D = 40; dem = 10500; } p.D = D; for (int j = 0; j < D; j++) { p.lb.push_back(U[j].lo); p.ub.push_back(U[j].hi); }
    p.f = [&](const double *x) { double y[64], s = 0; rep(U, D, dem, x, y); for (int j = 0; j < D; j++) s += cost(U[j], y[j]); return s; };
  } else { if (S == "ed3") { U = ED3; D = 3; dem = 850; } else { U = S == "ed40std" ? ED40STD : ED40LISTED; D = 40; dem = 10500; } p.D = D; for (int j = 0; j < D; j++) { p.lb.push_back(U[j].lo); p.ub.push_back(U[j].hi); }
    p.f = [&](const double *x) { double s = 0, q = 0; for (int j = 0; j < D; j++) { s += cost(U[j], x[j]); q += x[j]; } return s + 1e5 * (dem - q) * (dem - q); }; }
  if (std::string(v[6]) == "MASK") { char b[80]; while (scanf("%64s", b) == 1) { char on[64]; for (int j = 0; j < 64; j++) on[j] = b[j] == '1'; printf("%.6f\n", Wind(F, atof(v[4])).power(on)); } return 0; }   // farm power of given layouts, speed = MAXFE
  if (std::string(v[6]) == "EVAL") { double b[128]; while (true) { for (int j = 0; j < p.D; j++) if (scanf("%lf", b + j) != 1) return 0; printf("%.12e\n", p.f(b)); } }
  while (std::getline(al, a, ',')) for (int r = r0; r < r0 + R; r++) {
      Rng g(1000003ULL * F + 7919ULL * r + 31ULL * D + 1); noise = Rng(99991ULL * F + r); Eval EV(p, B); if (getenv("THREADS")) EV.threads = atoi(getenv("THREADS")); 
#ifdef EXT
      std::vector<int> sz; if (getenv("POPLOG")) EV.sizes = &sz;
#endif
      auto t0 = std::chrono::steady_clock::now();
      if (!runAlg(a, EV, g, U != 0 && S.back() != 'r')) { fprintf(stderr, "unknown algorithm %s\n", a.c_str()); return 1; }
      double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); double e = EV.best;
      if (S == "cec" && e < 1e-8) e = 0;     // CEC reporting rule
#ifdef EXT
      if (EV.sizes) { for (int q : sz) printf("%d ", q); printf("\n"); continue; }   // population size per iteration (POPLOG=1)
#endif
      printf("%s,%d,%d,%s,%d,%.10e,%ld,%.4f,", S.c_str(), F, D, a.c_str(), r, e, EV.fe, sec);
      if (S == "wind") { char on[64]; Wind::decode(EV.bx.data(), on); for (int j = 0; j < 64; j++) putchar('0' + on[j]); }
      else if (U && S.back() == 'r') { double q[64]; rep(U, D, dem, EV.bx.data(), q); for (int j = 0; j < D; j++) printf("%.7f%s", q[j], j < D - 1 ? " " : ""); }
      else if (U) for (int j = 0; j < D; j++) printf("%.7f%s", EV.bx[j], j < D - 1 ? " " : ""); else for (int j = 4; j < 100; j += 5) printf("%.5e%s", EV.trace[j], j < 99 ? " " : "");
      printf("\n"); fflush(stdout); }
}
