import matplotlib
matplotlib.use("Agg")
import numpy as np
import uproot
import matplotlib.pyplot as plt
from scipy.stats import norm
from iminuit import Minuit
from iminuit.cost import ExtendedBinnedNLL

#citanje
x = uproot.open("Gauss.root")["tree"]["x_observed"].array(library="np")
N = len(x)
print("broj dogadaja N =", N)

def model_pdf(xv, mu, sigma):       # C * Gauss(x, mu, sigma) = ocekivani broj dogadaja po binu
    return C * norm.pdf(xv, mu, sigma)

def scaled_cdf(xe, mu, sigma):      # kumulativ za binirani fit
    return N * norm.cdf(xe, mu, sigma)

#A) fit C * Gauss(x, mu, sigma)
lo, hi, nbins = 80, 120, 40
counts, edges = np.histogram(x, bins=nbins, range=(lo, hi))
width = edges[1] - edges[0]
C = N * width                       # normalizacija: povrsina = broj dogadaja


cost = ExtendedBinnedNLL(counts, edges, scaled_cdf)
m = Minuit(cost, mu=100, sigma=5)
m.limits["sigma"] = (0.1, None)
m.migrad(); m.hesse()
mu_fit, sig_fit = m.values["mu"], m.values["sigma"]
print(f"A) mu    = {mu_fit:.3f} +- {m.errors['mu']:.3f}")
print(f"A) sigma = {sig_fit:.3f} +- {m.errors['sigma']:.3f}")
print("   valid:", m.valid, " fval:", round(m.fval, 2))

xs = np.linspace(lo, hi, 400)
plt.figure()
plt.hist(x, bins=nbins, range=(lo, hi), color="steelblue", alpha=0.7, label="x_observed")
plt.plot(xs, model_pdf(xs, mu_fit, sig_fit), "r-", lw=2,
         label=rf"$C\cdot$Gauss, $\mu$={mu_fit:.2f}, $\sigma$={sig_fit:.2f}")
plt.xlabel("x_observed"); plt.ylabel("Events / 1 unit"); plt.legend()
plt.savefig("problem2A.png", dpi=120)


#B) -2ln(L) na mrezi (mu, sigma)
mus = np.arange(80, 120 + 1e-9, 2)            # 80, 82, ..., 120
sigmas = np.arange(5, 10 + 1e-9, 0.1)         # 5, 5.1, ..., 10

def minus2lnL(mu, sigma):
    return -2 * np.sum(norm.logpdf(x, mu, sigma))

Z = np.array([[minus2lnL(mu, s) for mu in mus] for s in sigmas])   # redovi = sigma, stupci = mu
i, j = np.unravel_index(np.argmin(Z), Z.shape)
print(f"B) minimum na mrezi: mu = {mus[j]:.1f}, sigma = {sigmas[i]:.1f}, -2lnL = {Z[i, j]:.2f}")

# fina minimizacija iste funkcije (iminuit)
mB = Minuit(minus2lnL, mu=mus[j], sigma=sigmas[i])
mB.errordef = 1   # za -2lnL (kao chi2); za -lnL bi bilo 0.5
mB.limits["sigma"] = (0.1, None)
mB.migrad(); mB.hesse()
print(f"B) minimizacija: mu = {mB.values['mu']:.3f} +- {mB.errors['mu']:.3f}, "
      f"sigma = {mB.values['sigma']:.3f} +- {mB.errors['sigma']:.3f}")
print(f"   analiticki (srednja vr., std): {x.mean():.3f}, {x.std():.3f}")

MU, SIG = np.meshgrid(mus, sigmas)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(projection="3d")
surf = ax.plot_surface(MU, SIG, Z, cmap="viridis", edgecolor="none")
ax.set_xlabel(r"$\mu$"); ax.set_ylabel(r"$\sigma$"); ax.set_zlabel(r"$-2\ln L$", labelpad=18); ax.tick_params(axis="z", pad=6)
fig.colorbar(surf, shrink=0.6, label=r"$-2\ln L$")
plt.savefig("problem2B.png", dpi=120)


