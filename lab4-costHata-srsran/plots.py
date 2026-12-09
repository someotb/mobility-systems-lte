import numpy as np
import matplotlib.pyplot as plt

d = np.array([1000, 2000, 3000, 5000])
rsrp = np.array([-82, -92, -98, -104])
sinr = np.array([26, 15, 9, 4])
rsrq = -10 * np.log10(2 + 12 / (10 ** (sinr / 10)))

plt.figure(figsize=(8, 8))

plt.subplot(3, 1, 1)
plt.plot(d, rsrp, marker='o')
plt.ylabel('RSRP, дБм')
plt.grid(True)

plt.subplot(3, 1, 2)
plt.plot(d, sinr, marker='o')
plt.ylabel('SINR, дБ')
plt.grid(True)

plt.subplot(3, 1, 3)
plt.plot(d, rsrq, marker='o')
plt.ylabel('RSRQ, дБ')
plt.xlabel('Расстояние, м')
plt.grid(True)

plt.tight_layout()
plt.show()