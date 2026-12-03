import numpy as np
import uproot
import awkward as ak
import matplotlib.pyplot as plt


#racunanje invarijantne mase za parove elektrona
def inv_mass(sl):
    Es, pxs, pys, pzs = (np.sum(v[:, sl], axis=1) for v in (E, px, py, pz))
    m2 = Es**2 - pxs**2 - pys**2 - pzs**2
    return np.sqrt(np.maximum(m2, 0))

#Accept Reject metoda
def accept_reject(pdf, x_min, x_max, y_max, n):
    samples = []
    while(len(samples)<n):
        x = np.random.uniform(x_min,x_max)
        y = np.random.uniform(0, y_max)
        if y < pdf(x):
            samples.append(x)
    return np.array(samples)

#Citanje podataka iz root filea.  
tree = uproot.open("TnPpairs_MC.root")["Events"] #Mijenjati putanju po potrebi
niz = tree.arrays(["ele_pt", "ele_eta", "ele_phi"], entry_stop=10000)
pt  = niz["ele_pt"]
eta = niz["ele_eta"]
phi = niz["ele_phi"]

#Transformacija koordinata
px = pt * np.cos(phi)
py = pt * np.sin(phi)
pz = pt * np.sinh(eta)
E  = np.sqrt(px**2 + py**2 + pz**2)   # m = 0

mass = inv_mass(slice(0, 2))  #funkcija slice uzima samo prve dvije cestice s indeksima 0 i 1.

#NORMALIZACIJA 
C = 0.5 / (1 - np.exp(-5))
pdf = lambda x: C * np.exp(-0.5 * x)

background = accept_reject(pdf, 0, 10, C, 10_000)

#Crtanje grafa
bins = np.linspace(0, 10, 101)
xs = np.linspace(0, 10, 500)

plt.hist(mass, bins=bins, density=True, histtype="step", lw=1.5,
         color="blue", label=r"$J/\Psi \to e^-e^+$ invariant mass")
plt.hist(background, bins=bins, density=True, alpha=0.4,
         color="gray", label="background (acceptance-rejection)")
plt.plot(xs, pdf(xs), "r-", lw=2, label=r"PDF $C\,e^{-0.5x}$")

plt.xlabel("Invariant mass [GeV]")
plt.ylabel("Normalized events")
plt.legend()
plt.savefig("problem1.png")
plt.show()
