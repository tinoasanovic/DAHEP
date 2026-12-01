import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def exp_pdf(t, tau):
    """f(t, tau) = 1/tau exp(-t/tau)"""
    return np.exp(-t/tau) / tau


def likelihood(t, tau):
    """L(tau) = umnozak f(ti; tau) po svim mjerenjima"""
    return np.prod(exp_pdf(t, tau))


def log_likelihood(t, tau):
    """ln L(tau) = suma ln f(ti; tau) = suma (-ln(tau) - ti/tau)"""
    return np.sum(-np.log(tau) - t/tau)


#Sva mjerenja iz decay.txt
putanja = Path(__file__).resolve().parent / "decay.txt"
t = np.loadtxt(putanja)
N = len(t)
print("Broj mjerenja N =", N)

#Zasto ln L: umnozak 10000 brojeva manjih od 1 padne na 0 (underflow),
#dok je zbroj logaritama obican broj
print("L(tau=1.25)    =", likelihood(t, 1.25))
print("ln L(tau=1.25) =", log_likelihood(t, 1.25))


#-2 ln L skeniran po tau
tau_vrijednosti = np.linspace(1.20, 1.31, 2000)
m2lnL = np.array([-2 * log_likelihood(t, tau) for tau in tau_vrijednosti])

#Minimum od -2 ln L = maksimum od L -> procjena tau
i_min = np.argmin(m2lnL)
tau_hat = tau_vrijednosti[i_min]
m2lnL_min = m2lnL[i_min]

#Nesigurnost: tau gdje -2 ln L naraste za 1 iznad minimuma
#(linearna interpolacija lijevo i desno od minimuma)
razina = m2lnL_min + 1
tau_lijevo = np.interp(razina, m2lnL[:i_min+1][::-1], tau_vrijednosti[:i_min+1][::-1])
tau_desno  = np.interp(razina, m2lnL[i_min:],         tau_vrijednosti[i_min:])
sigma_dolje = tau_hat - tau_lijevo
sigma_gore  = tau_desno - tau_hat

print(f"\ntau_hat = {tau_hat:.4f} -{sigma_dolje:.4f} +{sigma_gore:.4f}")

#Provjera analiticki: tau_hat = srednja vrijednost, sigma = tau_hat / sqrt(N)
print(f"Analiticki: tau_hat = {t.mean():.4f} +- {t.mean()/np.sqrt(N):.4f}")


#Crtanje
plt.plot(tau_vrijednosti, m2lnL, label=r"$-2\ln L(\tau)$")
plt.axhline(razina, color="gray", ls=":", label=r"$-2\ln L_{min} + 1$")
plt.axvline(tau_hat, color="red", ls="--", label=rf"$\hat\tau$ = {tau_hat:.4f}")
plt.axvspan(tau_lijevo, tau_desno, color="red", alpha=0.15,
            label=rf"$\pm\sigma$: [{tau_lijevo:.4f}, {tau_desno:.4f}]")
plt.xlabel(r"$\tau$")
plt.ylabel(r"$-2\ln L$")
plt.legend()
plt.tight_layout()
plt.savefig("m2lnL.png")
plt.show()
