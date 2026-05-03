import numpy as np
import matplotlib.pyplot as plt
import math

mu = 20
sigma = 4.382

x = np.linspace(mu - 4*sigma, mu + 4*sigma, 500)

y = (1 / (sigma * math.sqrt(2 * math.pi))) * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

plt.figure(figsize=(8,5))
plt.plot(x, y)

# highlight tail
x_tail = np.linspace(29.5, mu + 4*sigma, 200)
y_tail = (1 / (sigma * math.sqrt(2 * math.pi))) * np.exp(-((x_tail - mu) ** 2) / (2 * sigma ** 2))

plt.fill_between(x_tail, y_tail)

plt.axvline(29.5, linestyle='--', label='continuity correction')

plt.title("Normal Approximation (Tail Probability)")
plt.xlabel("Number of Successes")
plt.ylabel("Density")
plt.legend()
plt.grid()
plt.show()