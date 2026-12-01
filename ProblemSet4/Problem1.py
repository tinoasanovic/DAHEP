import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_column(path):
    """Jedan broj po retku -> 1D numpy polje.
    Npr. decay.txt:  0.55 / 0.08 / 0.37 ..."""
    return np.loadtxt(path)

def plot_hist(data, bins=50, xlabel="x", fname=None, density=False):
    """Histogram procitanih podataka."""
    plt.hist(data, bins=bins, histtype="step", color="black", density=density)
    plt.xlabel(xlabel)
    plt.ylabel("Gustoca vjerojatnosti" if density else "Broj dogadaja")
    if fname: plt.savefig(fname)


if __name__ == "__main__":
    # Primjer: decay.txt iz ProblemSet4 (jedan broj po retku)
    from pathlib import Path
    path = Path(__file__).resolve().parent / "decay.txt"   #decay.txt je u istoj mapi kao skripta

    t = read_column(path)
    print("Prvih 5 vrijednosti:", t[:5])
    print("Broj podataka:", len(t))

    plot_hist(t, bins=50, xlabel="t", fname="decay_hist.png")
    plt.show()