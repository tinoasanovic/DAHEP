"""PDF, CDF i vjerojatnosti (Gauss). Svaka funkcija je samostalna: kopiraj sto trebas."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import erf
from scipy.integrate import cumulative_trapezoid


# ---------- PDF ----------
def gauss_pdf(x, mu=0.0, sigma=1.0):
    """f(x) = 1/(sigma sqrt(2pi)) exp(-(x-mu)^2 / (2 sigma^2))"""
    x = np.asarray(x, dtype=float)
    return np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))


# ---------- CDF ----------
def gauss_cdf_erf(x, mu=0.0, sigma=1.0):
    """Analiticki: Phi(x) = 0.5 [1 + erf((x-mu)/(sigma sqrt2))]"""
    x = np.asarray(x, dtype=float)
    return 0.5 * (1 + erf((x - mu) / (sigma * np.sqrt(2))))


def cdf_numeric(pdf, x, lower=None):
    """CDF numerickom integracijom bilo koje PDF na mrezi x (rastuca).
    lower: ako zelis dodati povrsinu lijevo od x[0], proslijedi je kao broj."""
    cdf = cumulative_trapezoid(pdf(x), x, initial=0)
    return cdf + (0 if lower is None else lower)


# ---------- Vjerojatnosti ----------
def prob_above(a, mu, sigma):
    """P(X > a)"""
    return norm.sf(a, mu, sigma)


def prob_below(b, mu, sigma):
    """P(X < b)"""
    return norm.cdf(b, mu, sigma)


def prob_between(a, b, mu, sigma):
    """P(a < X < b)"""
    return norm.cdf(b, mu, sigma) - norm.cdf(a, mu, sigma)


def prob_independent(p, n=2):
    """n neovisnih dogadaja, svaki s vjerojatnosti p: P = p^n"""
    return p ** n


def n_sigma(value, mu, sigma):
    """Koliko sigma je value udaljen od mu."""
    return (value - mu) / sigma


# ---------- Crtanje ----------
def plot_gaussians(params, xlim=(-8, 8), fname=None):
    """params = [(mu1, s1), (mu2, s2), ...]"""
    x = np.linspace(*xlim, 1000)
    for mu, s in params:
        plt.plot(x, gauss_pdf(x, mu, s), label=rf"$\mu$={mu}, $\sigma$={s}")
    plt.xlabel("x"); plt.ylabel("PDF"); plt.legend(); plt.grid(alpha=0.3)
    if fname: plt.savefig(fname)


def plot_cdf(mu=0, sigma=1, xlim=(-5, 5), fname=None):
    x = np.linspace(*xlim, 1000)
    plt.plot(x, gauss_cdf_erf(x, mu, sigma), "r", lw=2, label="CDF (erf)")
    plt.plot(x, cdf_numeric(lambda t: gauss_pdf(t, mu, sigma), x,
                            lower=gauss_cdf_erf(x[0], mu, sigma)), "b--", label="CDF (numericki)")
    plt.plot(x, gauss_pdf(x, mu, sigma), color="gray", alpha=0.6, label="PDF")
    plt.xlabel("x"); plt.ylabel("CDF"); plt.legend(); plt.grid(alpha=0.3)
    if fname: plt.savefig(fname)


def plot_probability_region(mu, sigma, a=None, b=None, xlim=None, fname=None):
    """Osjencaj povrsinu P(a<X<b). a=None -> -inf, b=None -> +inf."""
    xlim = xlim or (mu - 5 * sigma, mu + 5 * sigma)
    x = np.linspace(*xlim, 1000)
    lo = xlim[0] if a is None else a
    hi = xlim[1] if b is None else b
    xs = np.linspace(lo, hi, 300)
    p = prob_between(lo, hi, mu, sigma)
    plt.plot(x, gauss_pdf(x, mu, sigma), "k")
    plt.fill_between(xs, gauss_pdf(xs, mu, sigma), alpha=0.4, color="red", label=f"P = {p:.4f}")
    plt.xlabel("x"); plt.ylabel("PDF"); plt.legend()
    if fname: plt.savefig(fname)
    return p
