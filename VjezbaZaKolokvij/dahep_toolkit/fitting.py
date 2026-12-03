"""Fitovi s nesigurnostima, chi2 skeniranje, MLE. Funkcije primaju model i podatke kao argumente."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, minimize
from scipy.stats import chi2 as chi2_dist


# ---------- chi2 fit (curve_fit) ----------
def chi2_fit(model, x, y, y_err, p0=None):
    """Tezinski chi2 fit. Vraca dict: params, errors, cov, chi2, ndf, pvalue."""
    x, y, y_err = map(np.asarray, (x, y, y_err))
    popt, pcov = curve_fit(model, x, y, p0=p0, sigma=y_err, absolute_sigma=True)
    perr = np.sqrt(np.diag(pcov))
    chi2 = np.sum(((y - model(x, *popt)) / y_err) ** 2)
    ndf = len(x) - len(popt)
    return dict(params=popt, errors=perr, cov=pcov, chi2=chi2, ndf=ndf,
                pvalue=chi2_dist.sf(chi2, ndf))


def print_fit(res, names=None):
    names = names or [f"p{i}" for i in range(len(res["params"]))]
    for n, v, e in zip(names, res["params"], res["errors"]):
        print(f"{n} = {v:.5g} +- {e:.2g}")
    print(f"chi2/ndf = {res['chi2']:.2f}/{res['ndf']} = {res['chi2']/res['ndf']:.2f}, p = {res['pvalue']:.3f}")


def plot_fit(model, x, y, y_err, res, xlabel="x", ylabel="y", label="fit", fname=None):
    xs = np.linspace(min(0, np.min(x)), np.max(x) * 1.05, 300)
    plt.errorbar(x, y, yerr=y_err, fmt="o", color="black", capsize=3, label="podaci")
    plt.plot(xs, model(xs, *res["params"]), "r-", label=label)
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.legend(); plt.grid(alpha=0.3)
    if fname: plt.savefig(fname)


# ---------- chi2 skeniranje jednog parametra ----------
def chi2_scan(model, x, y, y_err, theta_grid):
    """chi2(theta) za model(x, theta) na mrezi theta."""
    x, y, y_err = map(np.asarray, (x, y, y_err))
    return np.array([np.sum(((y - model(x, t)) / y_err) ** 2) for t in theta_grid])


def scan_estimate(theta_grid, chi2_vals):
    """theta_hat iz minimuma, sigma iz chi2_min + 1 (linearna interpolacija presjeka)."""
    i = np.argmin(chi2_vals)
    th, c0 = theta_grid[i], chi2_vals[i]
    level = c0 + 1
    left = np.interp(level, chi2_vals[:i + 1][::-1], theta_grid[:i + 1][::-1])
    right = np.interp(level, chi2_vals[i:], theta_grid[i:])
    return th, th - left, right - th, c0


def plot_chi2_scan(theta_grid, chi2_vals, xlabel=r"$\theta$", fname=None):
    th, s_lo, s_hi, c0 = scan_estimate(theta_grid, chi2_vals)
    plt.plot(theta_grid, chi2_vals, "b", label=r"$\chi^2(\theta)$")
    plt.axhline(c0 + 1, color="gray", ls="--", label=r"$\chi^2_{min}+1$")
    plt.axvline(th, color="red", ls="--", label=fr"$\hat\theta$={th:.3f}")
    plt.axvline(th - s_lo, color="green", ls="--", label=fr"$-\sigma$={th - s_lo:.3f}")
    plt.axvline(th + s_hi, color="green", ls="--", label=fr"$+\sigma$={th + s_hi:.3f}")
    plt.xlabel(xlabel); plt.ylabel(r"$\chi^2$"); plt.legend(); plt.grid(alpha=0.3)
    if fname: plt.savefig(fname)
    return th, s_lo, s_hi, c0


def propagate_inverse(theta, sigma_theta):
    """m = 1/theta -> sigma_m = sigma_theta / theta^2"""
    return 1 / theta, sigma_theta / theta ** 2


# ---------- Analiticki linearni fit kroz ishodiste ----------
def slope_through_origin(x, y, y_err):
    """theta = sum(x y / s^2) / sum(x^2 / s^2), sigma = 1/sqrt(sum(x^2 / s^2))"""
    x, y, s = map(np.asarray, (x, y, y_err))
    w = 1 / s ** 2
    return np.sum(w * x * y) / np.sum(w * x * x), 1 / np.sqrt(np.sum(w * x * x))


# ---------- Maximum likelihood ----------
def mle_fit(pdf, data, p0, bounds=None):
    """Minimizira -ln L = -sum ln pdf(x_i | params). pdf(x, *params) mora biti normirana.
    Vraca parametre i procjenu nesigurnosti iz inverza Hessiana (BFGS)."""
    data = np.asarray(data)
    nll = lambda p: -np.sum(np.log(np.maximum(pdf(data, *p), 1e-300)))
    r = minimize(nll, p0, bounds=bounds, method="L-BFGS-B" if bounds else "BFGS")
    err = np.sqrt(np.diag(r.hess_inv.todense() if hasattr(r.hess_inv, "todense") else r.hess_inv))
    return r.x, err, r.fun


# ---------- Iminuit (ako je instaliran u cms) ----------
def minuit_chi2(model, x, y, y_err, start):
    """chi2 fit preko iminuit. start = {'k': 10.0, ...} (imena = argumenti modela)."""
    from iminuit import Minuit
    from iminuit.cost import LeastSquares
    m = Minuit(LeastSquares(x, y, y_err, model), **start)
    m.migrad(); m.hesse()
    return m
