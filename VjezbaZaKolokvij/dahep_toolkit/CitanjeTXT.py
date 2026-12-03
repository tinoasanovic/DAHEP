"""Citanje .txt datoteka s podacima (jedan ili vise stupaca brojeva)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_column(path):
    """Jedan broj po retku -> 1D numpy polje.
    Npr. decay.txt:  0.55 / 0.08 / 0.37 ..."""
    return np.loadtxt(path)


def read_columns(path, delimiter=None, skiprows=0, comments="#", usecols=None):
    """Vise stupaca -> svaki stupac kao zasebno polje.
    delimiter=None -> razmaci/tabovi; za CSV stavi ','.
    skiprows = broj redaka zaglavlja koje treba preskociti.
    Retci koji pocinju s '#' se ignoriraju.
    Primjer: x, y, sigma = read_columns("podaci.txt")"""
    data = np.loadtxt(path, delimiter=delimiter, skiprows=skiprows,
                      comments=comments, usecols=usecols, ndmin=2)
    return data.T                      # .T -> retci postaju stupci, pa se mogu raspakirati


def read_table(path, sep=r"\s+", header="infer", names=None):
    """Tablica s imenima stupaca -> pandas DataFrame.
    Ako prvi redak nisu imena stupaca: header=None, names=["x", "y", ...].
    Primjer: df = read_table("podaci.txt"); df["x"]"""
    return pd.read_csv(path, sep=sep, header=header, names=names, comment="#")


def read_lines(path):
    """Rucno citanje redak po redak (kad format nije cista tablica brojeva).
    Preskace prazne retke i komentare, vraca listu lista float-ova."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append([float(v) for v in line.replace(",", " ").split()])
    return rows


def describe(data, name="podaci"):
    """Brzi pregled: broj tocaka, min, max, srednja vrijednost, std."""
    data = np.asarray(data)
    print(f"{name}: N = {len(data)}, min = {data.min():.4g}, max = {data.max():.4g}, "
          f"mean = {data.mean():.4g}, std = {data.std(ddof=1):.4g}")


def plot_hist(data, bins=50, xlabel="x", fname=None, density=False):
    """Histogram procitanih podataka."""
    plt.hist(data, bins=bins, histtype="step", color="black", density=density)
    plt.xlabel(xlabel)
    plt.ylabel("Gustoca vjerojatnosti" if density else "Broj dogadaja")
    if fname: plt.savefig(fname)


if __name__ == "__main__":
    # Primjer: decay.txt iz ProblemSet4 (jedan broj po retku)
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "ProblemSet4" / "decay.txt"

    t = read_column(path)
    print("Prvih 5 vrijednosti:", t[:5])
    describe(t, "decay.txt")

    plot_hist(t, bins=50, xlabel="t", fname="decay_hist.png")
    plt.show()
