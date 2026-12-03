#Primjer ucitavanja root file, citanje i dohvatanje dogadaja. Racunanje invarijantne mase Higgsa i Z bozona te plotanje u histogram.

#Ucitavanje i otvaranje ROOT datoteke
import uproot
import awkward as ak
import numpy as np
import matplotlib.pyplot as plt

#Otvaranje datoteke preko njenog imena
f = uproot.open("ggH125_ZZ4lAnalysis.root")
print(f.keys()) #Pogledati sto je unutra

#Dohvacanje TTree-a u kojem su dogadaji
tree = f["ZZTree/candTree"]
print("Broj dogadaja:", tree.num_entries)

#Citanje grana LepPt, LepEta, LepPhi -> uproot ih vraca kao Awkward Arrays
#Svaki dogadaj ima listu od 4 leptona: [lep1, lep2, lep3, lep4]
leptoni = tree.arrays(["LepPt", "LepEta", "LepPhi"])
pt  = leptoni["LepPt"]
eta = leptoni["LepEta"]
phi = leptoni["LepPhi"]

print(leptoni.type)          #119596 * {LepPt: var * float32, ...}
print("pT prvog dogadaja:", pt[0].tolist())

#Raspodjela leptona po Z bozonima:
#leptoni 0 i 1 (prva dva) dolaze iz Z1, leptoni 2 i 3 (treci i cetvrti) iz Z2
z1_pt,  z2_pt  = pt[:, 0:2],  pt[:, 2:4]
z1_eta, z2_eta = eta[:, 0:2], eta[:, 2:4]
z1_phi, z2_phi = phi[:, 0:2], phi[:, 2:4]

print("Z1 leptoni pT (1. dogadaj):", z1_pt[0].tolist())
print("Z2 leptoni pT (1. dogadaj):", z2_pt[0].tolist())


#Transformacija koordinata (pt, eta, phi) -> (px, py, pz, E)
#Masa leptona = 0, pa je E = |p| = sqrt(px^2 + py^2 + pz^2)
px = pt * np.cos(phi)
py = pt * np.sin(phi)
pz = pt * np.sinh(eta)
E  = np.sqrt(px**2 + py**2 + pz**2)

#Invarijantna masa skupine leptona:
#zbroje se cetverovektori leptona, pa m^2 = E^2 - px^2 - py^2 - pz^2
def invarijantna_masa(od, do):
    E_uk  = ak.sum(E[:, od:do],  axis=1)
    px_uk = ak.sum(px[:, od:do], axis=1)
    py_uk = ak.sum(py[:, od:do], axis=1)
    pz_uk = ak.sum(pz[:, od:do], axis=1)
    m2 = E_uk**2 - px_uk**2 - py_uk**2 - pz_uk**2
    return np.sqrt(np.maximum(m2, 0))   #zastita od malih negativnih m2 (zaokruzivanje)

m_higgs = invarijantna_masa(0, 4)   #sva 4 leptona -> Higgs
m_z1    = invarijantna_masa(0, 2)   #prva 2 leptona -> Z1
#U ovom zadatku se tražilo samo za Z1 bozon i Higgs, pa nije potrebno bilo računati Z2!

print("Srednja masa Higgsa:", np.mean(m_higgs))
print("Srednja masa Z1:", np.mean(m_z1))

#Histogrami na istom grafu
bins = np.linspace(0, 200, 101)   #100 binova sirine 2 GeV
plt.hist(m_higgs, bins=bins, histtype="step", color="red",  label="Higgs (4 leptona)")
plt.hist(m_z1,    bins=bins, histtype="step", color="blue", label="Z1 (2 leptona)")
plt.xlabel("Invarijantna masa [GeV]")
plt.ylabel("Broj dogadaja / 2 GeV")
plt.legend()
plt.savefig("mase.png")
plt.show()
