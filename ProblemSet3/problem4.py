import numpy as np
import matplotlib.pyplot as plt

def generate(pdf, x_min, x_max, y_max, n):
    """Acceptance-rejection: vraca n brojeva po pdf-u i ukupan broj pokusaja."""
    samples = []
    trials = 0
    while len(samples) < n:
        x = np.random.uniform(x_min, x_max)
        y = np.random.uniform(0, y_max)
        trials += 1
        if pdf(x) > y:
            samples.append(x)
    return np.array(samples), trials

def gauss(x, mu=0, sigma=1):
    return np.exp(-(x - mu)**2 / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))

N = 10**4
x_min, x_max = -5, 5
y_max = 0.4                       # >= gauss(0) = 0.3989

data, trials = generate(gauss, x_min, x_max, y_max, N)

# rezultati
print(f"Prihvaceno brojeva : {len(data)}")
print(f"Ukupno pokusaja    : {trials}")
print(f"Ucinkovitost       : {len(data)/trials:.4f}")
print(f"Ocekivano pokusaja : {N * (x_max - x_min) * y_max:.0f}")
print(f"Srednja vrijednost : {data.mean():.3f}  (ocekivano 0)")
print(f"Std. devijacija    : {data.std():.3f}  (ocekivano 1)")

# histogram + teorijska krivulja
xs = np.linspace(x_min, x_max, 500)
plt.hist(data, bins=60, density=True, color="steelblue", alpha=0.7,
         label=f"generirano ({N} brojeva)")
plt.plot(xs, gauss(xs), "r", lw=2, label="Gauss(0, 1)")
plt.xlabel("x")
plt.ylabel("Probability density")
plt.title("Acceptance-rejection: Gauss(0, 1)")
plt.legend()
plt.savefig("problem4.png")
plt.show()