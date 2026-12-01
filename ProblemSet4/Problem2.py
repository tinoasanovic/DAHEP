import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import erf
from scipy.integrate import cumulative_trapezoid

def gauss_pdf(t=0.0, tau=1.0):
    """f(t, tau) = 1/tau exp(-t/tau)"""
    x = np.asarray(t, dtype=float)
    return np.exp(-t/tau) / tau


tau_vrijednosti = np.array([0.5, 1, 2, 4 ])
t = np.linspace(0,10,1000)

#Drugi dio zadatka gdje je trebalo integrirati PDF i uvrstiti podatke
t2, tau2 = 1.0, 2.0
P = 1 - np.exp(-t2/tau2)
print(P)

for tau in tau_vrijednosti:
    plt.plot(t, gauss_pdf(t, tau))

plt.xlabel("t")
plt.ylabel("PDF")
plt.legend()
plt.show()
