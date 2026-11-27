import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

F = np.array([1,2,3,4,5 ])
a = np.array([ 9.8, 21.2, 34.5, 39.9, 48.5])
sigma_a = np.array([1, 1.9, 3.1, 3.9, 5.1 ])

def funkcija(F, k):
    return k*F

fit_params, fit_covar = curve_fit(funkcija, F,a, sigma=sigma_a, absolute_sigma=True)
k = fit_params[0]
sigma_k = np.sqrt(fit_covar[0,0])

m = 1/k
sigma_m = sigma_k / k**2

chi2 = np.sum(((a - funkcija(F, k)) / sigma_a)**2)
ndf  = len(F) - 1
print(f"k = {k:.4f} +- {sigma_k:.4f}  (1/kg)")
print(f"m = {m:.3f} +- {sigma_m:.3f}  kg")
print(f"chi2/ndf = {chi2:.2f}/{ndf} = {chi2/ndf:.2f}")


Fx = np.linspace(0, F.max() * 1.05, 200)
plt.errorbar(F, a, yerr=sigma_a, fmt="o", color="black", capsize=3, label="mjerenja")
plt.plot(Fx, funkcija(Fx, k), "r-", label=f"fit: a = F/m, m = {m:.2f} $\\pm$ {sigma_m:.2f} kg")
plt.xlabel("F [N]")
plt.ylabel("a [m/s$^2$]")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("newton2.png")
plt.show()