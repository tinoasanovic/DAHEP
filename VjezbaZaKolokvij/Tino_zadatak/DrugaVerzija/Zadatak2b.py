import numpy as np
import uproot
import matplotlib.pyplot as plt
from iminuit import Minuit
from scipy.stats import chi2

x = uproot.open("Gauss_B.root")["tree"]["x_observed"].array(library="np")
N = len(x)
print("broj dogadaja N =", N)

#Histogram
counts, edges = np.histogram(x, bins=50, range=(75,125))
centers = (edges[:-1] + edges[1:]) / 2
bw = edges[1] - edges[0]

#C * Gauss
def gauss(x, mu, sigma):
    return N * bw / (np.sqrt(2 * np.pi) * sigma) * np.exp(-(x - mu)**2 / (2 * sigma**2))

# chi2 s greškama sqrt(n), bez praznih binova
def chi2_fun(mu, sigma):
    ok = counts > 0
    return np.sum((counts[ok] - gauss(centers[ok], mu, sigma))**2 / counts[ok])

# fit
m = Minuit(chi2_fun, mu=100, sigma=8)
m.errordef = Minuit.LEAST_SQUARES
m.migrad()

mu, sigma = m.values["mu"], m.values["sigma"]
ndf = np.sum(counts > 0) - 2
print(f"mu    = {mu:.2f} +- {m.errors['mu']:.2f}")
print(f"sigma = {sigma:.2f} +- {m.errors['sigma']:.2f}")
print(f"chi2/ndf = {m.fval/ndf:.2f}, p = {chi2.sf(m.fval, ndf):.3f}")

# graf
plt.errorbar(centers, counts, yerr=np.sqrt(counts), fmt="ko", label="x_observed")
xx = np.linspace(75, 125, 500)
plt.plot(xx, gauss(xx, mu, sigma), "r-", label=f"Fit: μ = {mu:.2f}, σ = {sigma:.2f}")
plt.xlabel("x")
plt.ylabel("Broj događaja")
plt.legend()
plt.show()