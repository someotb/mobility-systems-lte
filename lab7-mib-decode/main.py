import numpy as np
from matplotlib import pyplot as plt

fs = 23.04e6
N_fft = int(fs / 15e3)

iq = np.fromfile("rec.cfile", dtype=np.complex64).astype(np.complex128)
iq = iq - np.mean(iq)
iq = iq[: int(0.01 * fs)]


def gen_pss(root):
    n = np.arange(62)
    phase = np.where(
        n < 31,
        -np.pi * root * n * (n + 1) / 63.0,
        -np.pi * root * (n + 1) * (n + 2) / 63.0,
    )
    seq = np.exp(1j * phase)
    grid = np.zeros(N_fft, dtype=np.complex128)
    mid = N_fft // 2
    grid[mid - 31 : mid] = seq[:31]
    grid[mid + 1 : mid + 32] = seq[31:]
    ref = np.fft.ifft(np.fft.ifftshift(grid))
    return ref / np.linalg.norm(ref)


def gen_sss(nid1, nid2, subframe0=True):
    xs = np.zeros(31, dtype=int)
    xc = np.zeros(31, dtype=int)
    xz = np.zeros(31, dtype=int)
    xs[4] = xc[4] = xz[4] = 1
    for i in range(26):
        xs[i + 5] = (xs[i + 2] + xs[i]) % 2
        xc[i + 5] = (xc[i + 3] + xc[i]) % 2
        xz[i + 5] = (xz[i + 4] + xz[i + 2] + xz[i + 1] + xz[i]) % 2

    q_prime = nid1 // 30
    q = (nid1 + (q_prime * (q_prime + 1)) // 2) // 30
    m_prime = nid1 + (q * (q + 1)) // 2
    m0 = m_prime % 31
    m1 = (m0 + (m_prime // 31) + 1) % 31
    if not subframe0:
        m0, m1 = m1, m0

    n = np.arange(31)
    s0 = 1 - 2 * xs[(n + m0) % 31]
    s1 = 1 - 2 * xs[(n + m1) % 31]
    c0 = 1 - 2 * xc[(n + nid2) % 31]
    c1 = 1 - 2 * xc[(n + nid2 + 3) % 31]
    z1 = 1 - 2 * xz[(n + (m0 % 8)) % 31]

    d = np.zeros(62, dtype=np.complex128)
    d[0::2] = s0 * c0
    d[1::2] = s1 * c1 * z1
    return d / np.linalg.norm(d)


def gen_gold(c_init, length):
    nc = 1600
    x1 = np.zeros(nc + length + 31, dtype=int)
    x2 = np.zeros(nc + length + 31, dtype=int)
    x1[0] = 1
    for i in range(31):
        x2[i] = (c_init >> i) & 1
    for n in range(nc + length):
        x1[n + 31] = x1[n + 3] ^ x1[n]
        x2[n + 31] = x2[n + 3] ^ x2[n + 2] ^ x2[n + 1] ^ x2[n]
    return x1[nc : nc + length] ^ x2[nc : nc + length]


def viterbi(streams):
    polys = [0o133, 0o171, 0o165]
    n_bits = 40
    n_states = 64

    next_state = np.zeros((n_states, 2), dtype=int)
    out_val = np.zeros((n_states, 2, 3))
    for s in range(n_states):
        for u in (0, 1):
            reg = (u << 6) | s
            next_state[s, u] = (u << 5) | (s >> 1)
            for k, g in enumerate(polys):
                bit = bin(reg & g).count("1") % 2
                out_val[s, u, k] = 1.0 if bit == 0 else -1.0

    pm = np.zeros(n_states)
    prev_state = np.zeros((n_bits, n_states), dtype=int)
    prev_bit = np.zeros((n_bits, n_states), dtype=int)

    for _ in range(3):
        for t in range(n_bits):
            obs = streams[:, t]
            new_pm = np.full(n_states, -1e18)
            for s in range(n_states):
                for u in (0, 1):
                    ns = next_state[s, u]
                    m = pm[s] + np.dot(obs, out_val[s, u])
                    if m > new_pm[ns]:
                        new_pm[ns] = m
                        prev_state[t, ns] = s
                        prev_bit[t, ns] = u
            pm = new_pm

    state = int(np.argmax(pm))
    bits = np.zeros(n_bits, dtype=int)
    for t in range(n_bits - 1, -1, -1):
        bits[t] = prev_bit[t, state]
        state = prev_state[t, state]
    return bits


def crc16(bits):
    crc = 0
    for b in bits:
        crc ^= int(b) << 15
        if crc & 0x8000:
            crc = ((crc << 1) ^ 0x11021) & 0xFFFF
        else:
            crc = (crc << 1) & 0xFFFF
    return crc


# 1. Поиск PSS
roots = [25, 29, 34]
corr = np.array([np.convolve(iq, np.conj(gen_pss(r))[::-1], mode="same") for r in roots])
nid2 = int(np.argmax(np.max(np.abs(corr), axis=1)))
lag = int(np.argmax(np.abs(corr[nid2])))

# 2. Поиск SSS и проверка subframe 0 / 5
start = lag - N_fft // 2 - N_fft - 108
spec = np.fft.fftshift(np.fft.fft(iq[start : start + N_fft]))
mid = N_fft // 2
rx_sss = np.concatenate([spec[mid - 31 : mid], spec[mid + 1 : mid + 32]])

corr_sf0 = np.array([np.abs(np.vdot(gen_sss(i, nid2, True), rx_sss)) for i in range(168)])
corr_sf5 = np.array([np.abs(np.vdot(gen_sss(i, nid2, False), rx_sss)) for i in range(168)])

if np.max(corr_sf0) >= np.max(corr_sf5):
    nid1 = int(np.argmax(corr_sf0))
    sss_corr = corr_sf0
    lag_sf0 = lag
else:
    nid1 = int(np.argmax(corr_sf5))
    sss_corr = corr_sf5
    half_frame = int(0.005 * fs)
    lag_sf0 = lag + half_frame if lag + half_frame + 5 * N_fft < len(iq) else lag - half_frame

PCID = 3 * nid1 + nid2
print(f"PCI = {PCID} (N_ID_1 = {nid1}, N_ID_2 = {nid2})")

# 3. Вырезаем 4 символа PBCH (слот 1, символы 0..3)
pos = lag_sf0 - N_fft // 2 + N_fft
starts = []
for cp in [120, 108, 108, 108]:
    pos += cp
    starts.append(pos)
    pos += N_fft

syms = np.array([iq[s : s + N_fft] for s in starts])
syms_f = np.fft.fftshift(np.fft.fft(syms, axis=1), axes=1)
pbch_grid = np.concatenate([syms_f[:, mid - 36 : mid], syms_f[:, mid + 1 : mid + 37]], axis=1)

# 4. Оценка канала по CRS и эквализация
c_init = (1 << 10) * (7 * (1 + 1) + 0 + 1) * (2 * PCID + 1) + 2 * PCID + 1
c_crs = gen_gold(c_init, 440)
m_idx = np.arange(104, 116)
crs_ref = ((1 - 2 * c_crs[2 * m_idx]) + 1j * (1 - 2 * c_crs[2 * m_idx + 1])) / np.sqrt(2)

k_all = np.arange(72)
k_pilots = (PCID % 6) + 6 * np.arange(12)
H_pilots = pbch_grid[0, k_pilots] / crs_ref
H_all = np.interp(k_all, k_pilots, H_pilots.real) + 1j * np.interp(k_all, k_pilots, H_pilots.imag)
pbch_eq = pbch_grid / H_all

mask = (k_all % 3) != (PCID % 3)
pbch_syms = np.concatenate([pbch_eq[0, mask], pbch_eq[1, mask], pbch_eq[2], pbch_eq[3]])

# 5. Декодирование MIB
llr = np.empty(480)
llr[0::2] = pbch_syms.real
llr[1::2] = pbch_syms.imag

c_pbch = gen_gold(PCID, 1920)
p_col = np.array([
    1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31,
    0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30,
])
mat = np.concatenate([np.full(24, -1), np.arange(40)]).reshape(2, 32)
perm = mat[:, p_col].flatten(order="F")
perm = perm[perm >= 0]

bw_table = {0: 6, 1: 15, 2: 25, 3: 50, 4: 75, 5: 100}
phich_table = {0: "1/6", 1: "1/2", 2: "1", 3: "2"}
crc_masks = {1: 0x0000, 2: 0xFFFF, 4: 0x5555}

decoded = False
for phase in range(4):
    scram = 1 - 2 * c_pbch[phase * 480 : (phase + 1) * 480]
    e_120 = (llr * scram).reshape(4, 120).sum(axis=0)

    streams = np.zeros((3, 40))
    for k in range(3):
        streams[k, perm] = e_120[k * 40 : (k + 1) * 40]

    bits = viterbi(streams)
    calc_crc = crc16(bits[:24])
    rx_crc = 0
    for b in bits[24:]:
        rx_crc = (rx_crc << 1) | int(b)

    for n_tx, mask_val in crc_masks.items():
        if (calc_crc ^ rx_crc) == mask_val:
            mib = bits[:24]
            bw = bw_table.get(int((mib[0] << 2) | (mib[1] << 1) | mib[2]), -1)
            phich_dur = "Extended" if mib[3] else "Normal"
            phich_res = phich_table[int((mib[4] << 1) | mib[5])]
            sfn = 0
            for b in mib[6:14]:
                sfn = (sfn << 1) | int(b)
            sfn = (sfn << 2) | phase
            print(f"MIB OK! BW={bw} RB, Tx={n_tx}, SFN={sfn}, PHICH={phich_dur} (Ng={phich_res})")
            decoded = True
            break
    if decoded:
        break

if not decoded:
    print("CRC не сошёлся, смотри созвездие")

# 6. Графики
t_ms = np.arange(corr.shape[1]) / fs * 1000
plt.figure(figsize=(12, 5))
for i, r in enumerate(roots):
    plt.plot(t_ms, np.abs(corr[i]), label=f"Корень PSS = {r}, N_ID_2 = {i}")

plt.xlabel("Время, мс")
plt.ylabel("Модуль корреляции")
plt.title("Поиск PSS: корреляция принятого сигнала с эталонными последовательностями")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.figure(figsize=(12, 5))
plt.plot(np.arange(168), sss_corr)
plt.xlabel(r"Идентификатор группы соты $N_{ID}^{(1)}$")
plt.ylabel("Модуль корреляции")
plt.title("Поиск SSS: корреляция для 168 возможных значений $N_{ID}^{(1)}$")
plt.grid(True)
plt.tight_layout()

plt.figure(figsize=(6, 6))
plt.scatter(pbch_syms.real, pbch_syms.imag, s=15)
plt.xlabel("Синфазная составляющая (I)")
plt.ylabel("Квадратурная составляющая (Q)")
plt.title("Созвездие PBCH после оценки канала и эквализации (QPSK)")
plt.axis("equal")
plt.grid(True)
plt.tight_layout()

plt.show()