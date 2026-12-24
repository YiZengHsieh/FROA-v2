// Wind-farm layout: 32 turbines on an 8 x 8 grid (500 m spacing), random-key encoding, Katic wake model.
#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
struct Wind {
  static constexpr int G = 8, C = 64, T = 32; int nd; double U, k = 0.04, rho = 1.225, D = 101, S = 500; std::vector<double> ov;  // ov[d][i][j]: (D/(D+2kX))^2 A_ov/A at cell i caused by cell j
  std::vector<std::vector<int>> ord;
  Wind(int dirs, double speed) : nd(dirs), U(speed), ov((size_t)dirs * C * C, 0.0), ord(dirs) {
    double R0 = D / 2; for (int d = 0; d < nd; d++) { double th = 2 * M_PI * d / nd, cx = std::cos(th), sx = std::sin(th); std::vector<double> a(C), b(C);
      for (int i = 0; i < C; i++) { double x = (i % G) * S, y = (i / G) * S; a[i] = x * cx + y * sx; b[i] = -x * sx + y * cx; }
      ord[d].resize(C); std::iota(ord[d].begin(), ord[d].end(), 0); std::stable_sort(ord[d].begin(), ord[d].end(), [&](int i, int j) { return a[i] < a[j] - 1e-6; });
      for (int i = 0; i < C; i++) for (int j = 0; j < C; j++) { double X = a[i] - a[j]; if (X <= 1e-6) continue; double rw = R0 + k * X, q = std::fabs(b[i] - b[j]), A;
          if (q >= rw + R0) A = 0; else if (q <= rw - R0) A = 1; else { double a1 = std::acos((q * q + R0 * R0 - rw * rw) / (2 * q * R0)), a2 = std::acos((q * q + rw * rw - R0 * R0) / (2 * q * rw)); A = (R0 * R0 * (a1 - std::sin(2 * a1) / 2) + rw * rw * (a2 - std::sin(2 * a2) / 2)) / (M_PI * R0 * R0); }
          double g = D / (D + 2 * k * X); ov[((size_t)d * C + i) * C + j] = g * g * A; } } }
  static double tab(const double *t, double u) { if (u <= 2) return u < 2 ? 0 : t[0]; if (u >= 25) return t[23]; int i = (int)u - 2; double f = u - (int)u; return t[i] + f * (t[i + 1] - t[i]); }
  static void decode(const double *x, char *on) { int id[C]; for (int i = 0; i < C; i++) id[i] = i, on[i] = 0; std::nth_element(id, id + T - 1, id + C, [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); }); for (int i = 0; i < T; i++) on[id[i]] = 1; }
  double power(const char *on) const {   // mean farm power in kW over the wind directions
    static const double CT[24] = {.794,.891,.960,.962,.940,.924,.903,.864,.836,.813,.467,.371,.289,.231,.189,.157,.134,.115,.101,.089,.079,.071,.064,.058}, CP[24] = {.076,.279,.376,.421,.452,.469,.478,.478,.477,.439,.358,.283,.227,.184,.152,.127,.107,.091,.078,.067,.058,.051,.045,.040};
    double tot = 0, area = M_PI * D * D / 4; for (int d = 0; d < nd; d++) { double df[C]; int act[C], na = 0; for (int i : ord[d]) if (on[i]) {
          const double *o = &ov[((size_t)d * C + i) * C]; double s = 0; for (int q = 0; q < na; q++) { double z = df[act[q]] * o[act[q]]; s += z * z; } double u = std::max(0., U - std::sqrt(s));
          df[i] = u * (1 - std::sqrt(1 - std::min(.999, tab(CT, u)))); act[na++] = i; tot += std::min(3050., .5 * rho * area * u * u * u * tab(CP, u) / 1000); } } return tot / nd; }
  double operator()(const double *x) const { char on[C]; decode(x, on); return -power(on); }
};
