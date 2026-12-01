import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def exp_pdf(t, tau):
    """f(t, tau) = 1/tau exp(-t/tau)"""
    return np.exp(-t/tau) / tau


#1. dio: jedno mjerenje t = 1
tau_vrijednosti = np.linspace(0.1, 10, 1000)
t = 1.0
L = exp_pdf(t, tau_vrijednosti)           #L(tau) = f(t=1; tau)

tau_maks = tau_vrijednosti[np.argmax(L)]
print(f"Jedno mjerenje:   tau_max = {tau_maks:.3f}")


#2. dio: 100 mjerenja varijable t (prvih 100 iz decay.txt)
putanja = Path(__file__).resolve().parent / "decay.txt"
t_100 = np.loadtxt(putanja)[:100]

tau_vrijednosti_100 = np.linspace(0.5, 3, 1000)

#Za N mjerenja: L(tau) = f(t1; tau) * f(t2; tau) * ... * f(tN; tau)
#Racunamo ln L = suma ln f(ti; tau), jer umnozak vrlo malih brojeva brzo padne na 0
lnL_100 = np.array([np.sum(np.log(exp_pdf(t_100, tau))) for tau in tau_vrijednosti_100])

tau_maks_100 = tau_vrijednosti_100[np.argmax(lnL_100)]

#Nesigurnost: tau gdje ln L padne za 0.5 od maksimuma
unutar = tau_vrijednosti_100[lnL_100 >= lnL_100.max() - 0.5]
sigma_dolje = tau_maks_100 - unutar.min()
sigma_gore  = unutar.max() - tau_maks_100

print(f"100 mjerenja:     tau_max = {tau_maks_100:.3f} -{sigma_dolje:.3f} +{sigma_gore:.3f}")
print(f"Srednja vrijednost mjerenja = {t_100.mean():.3f}  (analiticki MLE)")


#Crtanje: lijevo jedno mjerenje, desno 100 mjerenja
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(tau_vrijednosti, L, label="L(τ), t = 1")
ax1.axvline(tau_maks, color="red", ls="--", label=f"max: τ = {tau_maks:.2f}")
ax1.set_xlabel("τ")
ax1.set_ylabel("L(τ)")
ax1.set_title("Jedno mjerenje")
ax1.legend()

ax2.plot(tau_vrijednosti_100, lnL_100, label="ln L(τ)")
ax2.axvline(tau_maks_100, color="red", ls="--", label=f"max: τ = {tau_maks_100:.3f}")
ax2.axhline(lnL_100.max() - 0.5, color="gray", ls=":", label="ln L_max − 0.5")
ax2.set_xlabel("τ")
ax2.set_ylabel("ln L(τ)")
ax2.set_title("100 mjerenja")
ax2.legend()

plt.tight_layout()
plt.savefig("likelihood.png")
plt.show()
