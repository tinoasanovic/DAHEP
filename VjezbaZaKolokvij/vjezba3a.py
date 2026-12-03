import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


#Definiramo 2 varijable mi i sigma s zadanim vrijednostima
mi, sigma = 200, 2

#Varijable p1 p2 p3 predstavljaju novu cesticu koja ce se stvoriti pod odredenim uvjetom
#norm.sf() nam daje vjerojatnost da je slučajna varijabla veća od zadane
p1 = norm.sf(205, mi, sigma)
p2 = norm.sf(199, mi, sigma) - norm.sf(201, mi, sigma)
p3_jedna = norm.sf(203, mi, sigma)
p3 = p3_jedna**2

print("Čestica s masom 205 GeV: ",p1) #Najobicniji format printanja
print(f"1) P(m > 205) = {p1:.5f}")
print(f"2) P(m > 199, m < 201) = {p2:.5f}")
print(f"3) P(m > 203)^2 = {p3:.5f}")

#Crtanje grafa
# crtež
x = np.linspace(190, 210, 1000)
plt.plot(x, norm.pdf(x, mi, sigma), color="black",
         label=f"$\\mu$={mi}, $\\sigma$={sigma}")

x1 = np.linspace(205, 210, 200)
plt.fill_between(x1, norm.pdf(x1, mi, sigma), color="red", alpha=0.5,
                 label=f"m >= 205: {p1:.4f}")

x2 = np.linspace(199, 201, 200)
plt.fill_between(x2, norm.pdf(x2, mi, sigma), color="blue", alpha=0.4,
                 label=f"199 < m < 201: {p2:.3f}")

x3 = np.linspace(203, 210, 200)
plt.fill_between(x3, norm.pdf(x3, mi, sigma), color="green", alpha=0.4,
                 label=f"m > 203 (jedna): {p3_jedna:.4f}")

plt.xlabel("Mass [GeV]")
plt.ylabel("Probability density")
plt.legend()
plt.savefig("gauss_prob.png")
plt.show()


