import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

mu, sigma = 200, 2
p1 = norm.sf(205, mu, sigma)


p2 = norm.sf(201,mu,sigma) - norm.sf(199,mu,sigma)

p_single = norm.sf(203, mu, sigma)
p3 = p_single**2

print(f"1) P(m >= 205)          = {p1:.5f}")
print(f"2) P(199 < m < 201)     = {p2:.5f}")
print(f"3) P(m > 203)^2         = {p3:.6f}")

#Crtanje grafa
# crtež
x = np.linspace(190, 210, 1000)
plt.plot(x, norm.pdf(x, mu, sigma), color="black",
         label=f"$\\mu$={mu}, $\\sigma$={sigma}")

x1 = np.linspace(205, 210, 200)
plt.fill_between(x1, norm.pdf(x1, mu, sigma), color="red", alpha=0.5,
                 label=f"m >= 205: {p1:.4f}")

x2 = np.linspace(199, 201, 200)
plt.fill_between(x2, norm.pdf(x2, mu, sigma), color="blue", alpha=0.4,
                 label=f"199 < m < 201: {p2:.3f}")

x3 = np.linspace(203, 210, 200)
plt.fill_between(x3, norm.pdf(x3, mu, sigma), color="green", alpha=0.4,
                 label=f"m > 203 (jedna): {p_single:.4f}")

plt.xlabel("Mass [GeV]")
plt.ylabel("Probability density")
plt.legend()
plt.savefig("gauss_prob.png")
plt.show()
