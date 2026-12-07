import numpy as np
import matplotlib.pyplot as plt

FS = 5.76e6
NFFT = 384

iq = np.fromfile("rec", dtype=np.complex64)

pos = np.argmax(np.abs(iq) > 0.00001)

n_time = int(FS * 0.010)
x = iq[pos : pos + n_time]
t = np.arange(len(x)) / FS * 1000

grid = []
for slot in range(1):
    for symbol in range(7):
        cp = 160 * NFFT // 2048 if symbol == 0 else 144 * NFFT // 2048

        ofdm = iq[pos + cp : pos + cp + NFFT]
        if len(ofdm) < NFFT:
            break

        spectrum = np.fft.fftshift(np.fft.fft(ofdm))
        grid.append(spectrum)
        pos += cp + NFFT

grid = np.array(grid)

plt.figure(1, figsize=(8,8))
plt.plot(t, np.abs(x), linewidth=0.8)
plt.title("LTE Downlink — Time Domain")
plt.xlabel("Time (ms)")
plt.ylabel("Amplitude")
plt.grid(True, alpha=0.4)

plt.figure(2, figsize=(8,8))
plt.imshow(np.abs(grid.T), aspect="auto", cmap="jet")
plt.title("LTE Resource Grid")
plt.xlabel("OFDM Symbol")
plt.ylabel("Subcarrier")
plt.colorbar(label="Amplitude")

plt.tight_layout()
plt.show()
