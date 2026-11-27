import numpy as np
import matplotlib.pyplot as plt

F       = np.array([1, 2, 3, 4, 5], dtype=float)
a       = np.array([9.8, 21.2, 34.5, 39.9, 48.5])
sigma_a = np.array([1.0, 1.9, 3.1, 3.9, 5.1])

def chi2(theta):
    return np.sum(((a - theta * F) / sigma_a)**2)

theta = np.linspace(8, 13, 2000)
chi2_vals = np.array([chi2(t) for t in theta])

# minimum
i_min = np.argmin(chi2_vals)
theta_hat = theta[i_min]
chi2_min = chi2_vals[i_min]

# presjek s chi2_min + 1 (linearna interpolacija)
level = chi2_min + 1
inside = theta[chi2_vals <= level]
theta_lo, theta_hi = inside.min(), inside.max()
sigma_theta = (theta_hi - theta_lo) / 2

# masa
m_hat = 1 / theta_hat
sigma_m = sigma_theta / theta_hat**2

print(f"theta_hat = {theta_hat:.3f} +- {sigma_theta:.3f}  1/kg")
print(f"chi2_min = {chi2_min:.2f}, ndf = {len(F)-1}")
print(f"m_hat = {m_hat:.4f} +- {sigma_m:.4f} kg")

plt.plot(theta, chi2_vals, "b", label=r"$\chi^2(\theta)$")
plt.axhline(level, color="gray", ls="--", lw=1, label=r"$\chi^2_{min}+1$")

# tri okomite isprekidane linije
plt.axvline(theta_hat,               color="red",   ls="--",
            label=fr"$\hat\theta$ = {theta_hat:.2f}")
plt.axvline(theta_hat - sigma_theta, color="green", ls="--",
            label=fr"$\hat\theta - \sigma_\theta$ = {theta_hat - sigma_theta:.2f}")
plt.axvline(theta_hat + sigma_theta, color="green", ls="--",
            label=fr"$\hat\theta + \sigma_\theta$ = {theta_hat + sigma_theta:.2f}")

plt.xlabel(r"$\theta = 1/m$ [kg$^{-1}$]")
plt.ylabel(r"$\chi^2$")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("chi2_scan.png")
plt.show()

