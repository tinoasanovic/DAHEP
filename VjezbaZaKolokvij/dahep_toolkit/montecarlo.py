"""Monte Carlo generatori: acceptance-rejection i inverzija CDF-a (samo iz uniformnog generatora)."""
import time
import numpy as np
import matplotlib.pyplot as plt


# ---------- Acceptance-rejection ----------
def accept_reject(pdf, x_min, x_max, y_max=None, n=10_000, rng=None):
    """Vraca (uzorak, broj_pokusaja).
    Par (x, y): x ~ U[x_min, x_max], y ~ U[0, y_max]; zadrzi x ako pdf(x) > y.
    y_max=None -> procijeni iz maksimuma pdf-a na mrezi (+5%).
    Vektorizirano u blokovima, brojac pokusaja je tocan."""
    rng = rng or np.random.default_rng()
    if y_max is None:
        y_max = pdf(np.linspace(x_min, x_max, 10_000)).max() * 1.05
    out, trials = [], 0
    have = 0
    while have < n:
        block = max(1000, 2 * (n - have))
        x = rng.uniform(x_min, x_max, block)
        y = rng.uniform(0, y_max, block)
        acc = pdf(x) > y
        # tocno brojanje pokusaja: prekini u trenutku kad je skupljeno dovoljno
        need = n - have
        idx = np.flatnonzero(acc)
        if len(idx) >= need:
            last = idx[need - 1]
            out.append(x[idx[:need]])
            trials += last + 1
            have = n
        else:
            out.append(x[idx])
            trials += block
            have += len(idx)
    return np.concatenate(out), trials


def accept_reject_loop(pdf, x_min, x_max, y_max, n):
    """Ista metoda, sporija 'udzbenicka' petlja (lakse za objasniti na ispitu)."""
    samples, trials = [], 0
    while len(samples) < n:
        x = np.random.uniform(x_min, x_max)
        y = np.random.uniform(0, y_max)
        trials += 1
        if pdf(x) > y:
            samples.append(x)
    return np.array(samples), trials


def expected_trials(n, x_min, x_max, y_max, area=1.0):
    """Ocekivani broj pokusaja = n * (pravokutnik / povrsina ispod pdf-a)."""
    return n * (x_max - x_min) * y_max / area


# ---------- Inverzija CDF-a ----------
def make_cdf_table(pdf, x_min, x_max, n_grid=20_000):
    """CDF na finoj mrezi (kumulativni trapez), normaliziran na 1."""
    x = np.linspace(x_min, x_max, n_grid)
    f = pdf(x)
    cdf = np.concatenate(([0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))))
    cdf /= cdf[-1]
    return x, cdf


def inversion_table(pdf, x_min, x_max, n=10_000, n_grid=20_000, rng=None):
    """Inverzija preko tablice CDF-a + interpolacija u obrnutom smjeru."""
    rng = rng or np.random.default_rng()
    x, cdf = make_cdf_table(pdf, x_min, x_max, n_grid)
    u = rng.uniform(0, 1, n)
    return np.interp(u, cdf, x)


def inversion_bisection(cdf_func, x_min, x_max, n=10_000, tol=1e-10, rng=None):
    """Inverzija: rjesava CDF(x)=u bisekcijom (vektorizirano). cdf_func mora biti rastuca."""
    rng = rng or np.random.default_rng()
    u = rng.uniform(0, 1, n)
    lo = np.full(n, float(x_min))
    hi = np.full(n, float(x_max))
    while (hi - lo).max() > tol:
        mid = 0.5 * (lo + hi)
        below = cdf_func(mid) < u
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


# ---------- Usporedba ----------
def compare_methods(pdf, cdf_func, x_min, x_max, y_max, n=10_000):
    """Usporedi broj uniformnih brojeva i vrijeme za sve metode."""
    res = {}
    t = time.perf_counter()
    s, trials = accept_reject(pdf, x_min, x_max, y_max, n)
    res["accept-reject"] = dict(time=time.perf_counter() - t, uniforms=2 * trials,
                                efficiency=n / trials, sample=s)
    t = time.perf_counter()
    s = inversion_table(pdf, x_min, x_max, n)
    res["inverzija (tablica)"] = dict(time=time.perf_counter() - t, uniforms=n,
                                      efficiency=1.0, sample=s)
    t = time.perf_counter()
    s = inversion_bisection(cdf_func, x_min, x_max, n)
    res["inverzija (bisekcija)"] = dict(time=time.perf_counter() - t, uniforms=n,
                                        efficiency=1.0, sample=s)
    for k, v in res.items():
        print(f"{k:24s} vrijeme={v['time']*1e3:8.2f} ms  uniformnih={v['uniforms']:>8d}  ucinkovitost={v['efficiency']:.3f}")
    return res


def plot_sample(sample, pdf, xlim, bins=60, label="generirano", fname=None):
    xs = np.linspace(*xlim, 500)
    plt.hist(sample, bins=bins, density=True, alpha=0.7, label=label)
    plt.plot(xs, pdf(xs), "r", lw=2, label="PDF")
    plt.xlabel("x"); plt.ylabel("gustoca"); plt.legend()
    if fname: plt.savefig(fname)
