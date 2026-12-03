"""
Druga verzija kolokvija gdje racunamu invarijantnu masu Z bozona koji se raspada u mion i antimion par.
"""
import numpy as np
import uproot
import awkward as ak
import matplotlib.pyplot as plt
from scipy.integrate import quad

tree = uproot.open("Zmumu_MC.root")["Events"] #Mijenjati putanju po potrebi
niz = tree.arrays(["nmu","mu_pt", "mu_eta", "mu_phi", "mu_charge"], entry_stop=20000)

#Preko maske provjeravamo uvjete i uzimamo događaje samo koji zadovoljavaju te uvjete....
maska = (niz["nmu"] == 2) & (ak.sum(niz["mu_charge"], axis = 1) == 0) & ak.all(niz["mu_pt"] > 20, axis = 1) & ak.all(abs(niz["mu_eta"]) < 2.4, axis = 1)

niz = niz[maska]

pt  = niz["mu_pt"]
eta = niz["mu_eta"]
phi = niz["mu_phi"]
charge = niz["mu_charge"]

print("Broj sačuvanih događaja je: ",len(pt))

masa_m = 0.10566 #GeV
#Transformacija koordinata i energija za 1. mion
px1 = pt[:, 0] * np.cos(phi[:, 0])
py1 = pt[:, 0] * np.sin(phi[:, 0])
pz1 = pt[:, 0] * np.sinh(eta[:, 0])
E1  = np.sqrt(px1**2 + py1**2 + pz1**2 + masa_m**2)

#Transformacija koordinata i energija za 2. mion
px2 = pt[:, 1] * np.cos(phi[:, 1])
py2 = pt[:, 1] * np.sin(phi[:, 1])
pz2= pt[:, 1] * np.sinh(eta[:, 1])
E2  = np.sqrt(px2**2 + py2**2 + pz2**2 + masa_m**2) 

#Zbrajanje komponenti
E_tot = E1 + E2
px_tot = px1 + px2
py_tot = py1 + py2
pz_tot = pz1 + pz2

M = np.sqrt(E_tot**2 - (px_tot**2 + py_tot**2 + pz_tot**2))
print(np.median(M)) #Samo provjera je li racuna dobru invarijantnu masu



#NORMALIZACIJA 
alfa, a, b = 0.04, 60, 120
C_analiticki = alfa / (np.exp(-alfa*a) - np.exp(-alfa * b))
print(C_analiticki)

#Inverse transform metoda
rng = np.random.default_rng()
u = rng.uniform(0, 1, 20000)
bkg = -np.log(np.exp(-alfa * a) - u * (np.exp(-alfa * a) - np.exp(-alfa * b))) / alfa

x_pdf = np.linspace(a, b, 500)
pdf = C_analiticki * np.exp(-alfa * x_pdf)

plt.figure(figsize=(8,6))
plt.hist(M, bins=60, range=(60,120), density=True, histtype="step", linewidth=1.5, label=r"$Z \to \mu^-\mu^+$ (MC)")
plt.hist(bkg, bins=60, range=(60, 120), density=True,
         histtype="stepfilled", alpha=0.4, label="Background")
plt.plot(x_pdf, pdf, "r-", linewidth=2,
         label=rf"PDF: $C e^{{-0.04x}}$, $C = {C_analiticki:.4f}$")
plt.xlabel(r"$M_{\mu\mu}$ [GeV]")
plt.ylabel("Normalized entries")
plt.legend()
plt.show()





