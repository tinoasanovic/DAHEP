import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import erf
from scipy.integrate import cumulative_trapezoid

x = np.linspace(-5, 5, 1000)

# 1) analitički: Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))
cdf_erf = 0.5 * (1 + erf(x / np.sqrt(2)))

# 2) numerička integracija gustoce (provjera)
pdf = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
cdf_num = cumulative_trapezoid(pdf, x, initial=0)
cdf_num += cdf_erf[0]          # dodaj povrsinu lijevo od -5 (~3e-7)

# 3) scipy
cdf_scipy = norm.cdf(x, 0, 1)

plt.plot(x, cdf_erf, color="red", lw=2, label=r"$\Phi(x)=\frac{1}{2}[1+\mathrm{erf}(x/\sqrt{2})]$")
plt.plot(x, cdf_num, "b--", label="numerical integral of PDF")
plt.plot(x, pdf, color="gray", alpha=0.6, label="PDF $\\varphi(x)$")
plt.axhline(0.5, color="black", lw=0.5, ls=":")
plt.xlabel("x")
plt.ylabel("CDF")
plt.title("CDF of Gauss($\\mu$=0, $\\sigma$=1)")
plt.xlim(-5, 5)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("cdf.png")
plt.show()

print("max razlika erf vs scipy:", np.max(np.abs(cdf_erf - cdf_scipy)))