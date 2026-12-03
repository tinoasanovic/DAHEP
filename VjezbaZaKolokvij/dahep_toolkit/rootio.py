"""ROOT -> uproot/awkward: citanje grana, invarijantna masa, histogrami."""
import numpy as np
import uproot
import awkward as ak
import matplotlib.pyplot as plt


def read_branches(path, tree, branches):
    """Vraca dict {ime: awkward array}. tree npr. 'ZZTree/candTree'."""
    with uproot.open(path) as f:
        return {b: f[tree][b].array() for b in branches}


def to_cartesian(pt, eta, phi):
    """px = pT cos(phi), py = pT sin(phi), pz = pT sinh(eta)"""
    return pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)


def invariant_mass(pt, eta, phi, idx=None):
    """Invarijantna masa (m_leptona = 0) zbroja cestica po dogadaju.
    idx = lista indeksa cestica, npr. [0, 1] za Z1, None za sve."""
    px, py, pz = to_cartesian(pt, eta, phi)
    if idx is not None:
        px, py, pz = px[:, idx], py[:, idx], pz[:, idx]
    E = np.sqrt(px ** 2 + py ** 2 + pz ** 2)
    sE, sx, sy, sz = (ak.sum(v, axis=1) for v in (E, px, py, pz))
    m2 = sE ** 2 - sx ** 2 - sy ** 2 - sz ** 2
    return np.sqrt(np.maximum(ak.to_numpy(m2), 0))


def plot_masses(masses, colors, labels, bins=np.linspace(0, 200, 101), fname=None):
    for m, c, l in zip(masses, colors, labels):
        plt.hist(m, bins=bins, color=c, label=l)
    plt.xlabel("Invariant mass [GeV]"); plt.ylabel("Events / %.0f GeV" % (bins[1] - bins[0]))
    plt.legend()
    if fname: plt.savefig(fname)


def list_tree(path):
    """Ispis sadrzaja ROOT datoteke (kao _file0->ls())."""
    with uproot.open(path) as f:
        for k, cls in f.classnames().items():
            print(k, cls)
