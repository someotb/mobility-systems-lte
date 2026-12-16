import numpy as np
from matplotlib import pyplot as plt


def gen_zc(N=139, u=14):
    n = np.arange(N)
    return np.exp(-1j * np.pi * u * n * (n + 1) / N)


N = 139
u = 14
n = np.arange(N)
zc = gen_zc(N, u)
zc1 = gen_zc(N, 15)
zc2 = gen_zc(N, 16)

# Циклический сдвиг во времени на 30 отсчётов
zc_shift = np.roll(zc, 30)

# Сдвиг частоты: df_bins = u даёт сдвиг пика ровно на 1 отсчёт
df_bins = u
zc_cfo = zc * np.exp(1j * 2 * np.pi * df_bins * n / N)

ACF = np.fft.ifft(np.fft.fft(zc) * np.conj(np.fft.fft(zc))) / N
CCF = np.fft.ifft(np.fft.fft(zc) * np.conj(np.fft.fft(zc1))) / N
ACF_shift = np.fft.ifft(np.fft.fft(zc) * np.conj(np.fft.fft(zc_shift))) / N
ACF_cfo = np.fft.ifft(np.fft.fft(zc) * np.conj(np.fft.fft(zc_cfo))) / N

# 1. Модуль последовательности
plt.figure(1)
plt.plot(np.abs(zc), label=f"u = {u}")
plt.title("Модуль последовательности Задоффа–Чу")
plt.xlabel("Номер отсчёта, n")
plt.ylabel("|x(n)|")
plt.ylim(0, 1.4)
plt.grid(True)
plt.legend()

# 2. Созвездие
plt.figure(2)
plt.scatter(zc.real, zc.imag, s=20, label=f"u = {u}")
plt.scatter(zc1.real, zc1.imag, s=20, marker="x", label="u = 15")
plt.scatter(zc2.real, zc2.imag, s=20, marker="^", label="u = 16")
plt.title(f"Созвездие ZC (N = {N})")
plt.xlabel("I")
plt.ylabel("Q")
plt.axis("equal")
plt.grid(True)
plt.legend()

# 3. АКФ и ВКФ
plt.figure(3)
plt.plot(np.abs(ACF), label=f"АКФ (u={u})")
plt.plot(np.abs(CCF), label=f"ВКФ (u={u}, u=15)")
plt.title("Циклические АКФ и ВКФ")
plt.xlabel("Сдвиг, τ")
plt.ylabel("|R(τ)|")
plt.grid(True)
plt.legend()

# 4. Циклический сдвиг и сдвиг по частоте (CFO)
plt.figure(4)
plt.plot(np.abs(ACF), label="Без сдвига (пик в 0)")
plt.plot(np.abs(ACF_shift), label="Циклический сдвиг на 30")
plt.plot(np.abs(ACF_cfo), label=f"CFO (df = {df_bins} бинов -> пик в 1)")
plt.title("Влияние сдвига во времени и CFO на АКФ")
plt.xlabel("Сдвиг, τ")
plt.ylabel("|R(τ)|")
plt.grid(True)
plt.legend()

plt.show()
