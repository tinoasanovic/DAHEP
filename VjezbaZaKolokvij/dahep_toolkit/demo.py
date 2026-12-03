"""Demo: pokrece sve primjere iz Problem Seta 3 i Newton fita. Pokreni: python demo.py"""
import matplotlib
matplotlib.use("Agg")           # makni ovaj redak ako zelis prozore s grafovima
import numpy as np
import matplotlib.pyplot as plt

import distributions as d
import montecarlo as mc
import fitting as ft

# --- PS3 P1: vjerojatnosti Gauss(200, 2)
mu, s = 200, 2
p1 = d.prob_above(205, mu, s)
p2 = d.prob_between(199, 201, mu, s)
p3 = d.prob_independent(d.prob_above(203, mu, s), 2)
print(f"P(m>=205)={p1:.5f}  P(199<m<201)={p2:.5f}  P(2x m>203)={p3:.6f}")
plt.figure(); d.plot_gaussians([(0, 1), (2, 0.5), (-1, 2)], fname="g1.png")

# --- PS3 P2: CDF
plt.figure(); d.plot_cdf(fname="cdf.png")

# --- PS3 P3/P4: acceptance-rejection
pdf = lambda x: d.gauss_pdf(x, 0, 1)
data, trials = mc.accept_reject(pdf, -5, 5, 0.4, 10_000)
print(f"AR: {trials} pokusaja za 10^4 (ocekivano ~{mc.expected_trials(10_000, -5, 5, 0.4):.0f}), "
      f"mean={data.mean():.3f}, std={data.std():.3f}")
plt.figure(); mc.plot_sample(data, pdf, (-5, 5), fname="ar.png")

# --- PS3 P5: inverzija + usporedba
cdf = lambda x: d.gauss_cdf_erf(x, 0, 1)
mc.compare_methods(pdf, cdf, -5, 5, 0.4, 10_000)

# --- Newton fit: a = F/m
F = np.array([1, 2, 3, 4, 5.0]); a = np.array([9.8, 21.2, 34.5, 39.9, 48.5])
sa = np.array([1.0, 1.9, 3.1, 3.9, 5.1])
res = ft.chi2_fit(lambda F, m: F / m, F, a, sa, p0=[0.1])
ft.print_fit(res, ["m [kg]"])
plt.figure(); ft.plot_fit(lambda F, m: F / m, F, a, sa, res, "F [N]", "a [m/s^2]", fname="newton.png")

# --- chi2 skeniranje theta = 1/m
grid = np.linspace(8, 13, 2000)
c = ft.chi2_scan(lambda F, th: th * F, F, a, sa, grid)
plt.figure(); th, slo, shi, c0 = ft.plot_chi2_scan(grid, c, r"$\theta=1/m$", fname="scan.png")
m, sm = ft.propagate_inverse(th, (slo + shi) / 2)
print(f"scan: theta={th:.3f} (-{slo:.3f}/+{shi:.3f}), chi2min={c0:.2f}, m={m:.4f} +- {sm:.4f}")
print("analiticki:", ft.slope_through_origin(F, a, sa))
