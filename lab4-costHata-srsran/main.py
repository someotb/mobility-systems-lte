import numpy as np

bw = 5.76e6
NF = 5

f = 2680  # MHz
# d = [1, 2, 3, 5, 100]  # Km
d = 100
h_b = 30  # m
h_m = 1.5  # m
C_m = 0  # dB

a_hm = (1.1 * np.log10(f) - 0.7) * h_m - (1.56 * np.log10(f) - 0.8)  # m suburban

L = (
    46.3
    + 33.9 * np.log10(f)
    - 13.82 * np.log10(h_b)
    - a_hm
    + (44.9 - 6.55 * np.log10(h_b)) * np.log10(d)
    + C_m
)  # dB

k = 10 ** (-L / 20)

P_noise_db = -174 + 10 * np.log10(bw) + NF
P_noise_lin = 10 ** (P_noise_db / 10)
sigma = np.sqrt(P_noise_lin)

print(
    f"L: {L}\nk: {k}\nNoise: {P_noise_db} [dB]\nNoise: {P_noise_lin} [Amp]\nSigma: {sigma} [Amp]"
)
