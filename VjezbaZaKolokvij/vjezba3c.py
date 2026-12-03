import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# ------------------------------------------------------------
# Generator: acceptance-rejection
# ------------------------------------------------------------
def accept_reject(pdf, x_min, x_max, n=10_000):
    # visina pravokutnika: maksimum PDF-a na intervalu + 5 % margine
    xx = np.linspace(x_min, x_max, 10_000)
    y_max = pdf(xx).max() * 1.05

    uzorak = np.array([])
    while len(uzorak) < n:
        x = np.random.uniform(x_min, x_max, n)   # x ~ U[x_min, x_max]
        y = np.random.uniform(0, y_max, n)       # y ~ U[0, y_max]
        uzorak = np.concatenate([uzorak, x[pdf(x) > y]])   # zadrži x ako PDF(x) > y
    return uzorak[:n]

# ------------------------------------------------------------
# Korisnik definira PDF
# ------------------------------------------------------------
def pdf(x):
    return x**2 * np.exp(-x)

x_min, x_max = 0, 10

# ------------------------------------------------------------
# Generiranje i prikaz
# ------------------------------------------------------------
uzorak = accept_reject(pdf, x_min, x_max, n=10_000)

# PDF ne mora biti normaliziran za generiranje, ali za crtanje mora
norm, _ = quad(pdf, x_min, x_max)

plt.hist(uzorak, bins=50, range=(x_min, x_max), density=True,
         alpha=0.5, label="Generirani brojevi")
xx = np.linspace(x_min, x_max, 500)
plt.plot(xx, pdf(xx) / norm, "r-", label="PDF (normalizirana)")
plt.xlabel("x")
plt.ylabel("Gustoća vjerojatnosti")
plt.legend()
plt.show()