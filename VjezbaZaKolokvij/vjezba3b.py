import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import erf
from scipy.integrate import cumulative_trapezoid

#3. Vježbe ali preko gotovih funkcija!

def gauss_pdf(x, mu=0.0, sigma=1.0):
    """f(x) = 1/(sigma sqrt(2pi)) exp(-(x-mu)^2 / (2 sigma^2))"""
    x = np.asarray(x, dtype=float)
    return np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))

def gauss_cdf_erf(x, mu=0.0, sigma=1.0):
    """Analiticki: Phi(x) = 0.5 [1 + erf((x-mu)/(sigma sqrt2))]"""
    x = np.asarray(x, dtype=float)
    return 0.5 * (1 + erf((x - mu) / (sigma * np.sqrt(2))))

x = np.linspace(-5,5,1000)



plt.plot(x, gauss_pdf(x, 0, 1), color="black",
         label=f"$\\mu$={0}, $\\sigma$={1}")
plt.plot(x, gauss_cdf_erf(x, 0, 1))

plt.legend()
plt.savefig("gauss_prob.png")
plt.show()