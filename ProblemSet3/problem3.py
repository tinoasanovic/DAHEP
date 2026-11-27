import numpy as np
import matplotlib.pyplot as plt

def generator(pdf, x_min, x_max, y_max, n):
    samples = []
    while len(samples) < n:
        x = np.random.uniform(x_min, x_max)
        y = np.random.uniform(0, y_max)
        if y < pdf(x):
            samples.append(x)
    return np.array(samples) 

def gauss(x):
    return np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)

data = generator(gauss, -5, 5, gauss(0), 100000)
xs = np.linspace(-5, 5, 500)
plt.hist(data, bins=100, density=True, label="generirano")
plt.plot(xs, gauss(xs), "r", label="PDF")
plt.legend()
plt.show()