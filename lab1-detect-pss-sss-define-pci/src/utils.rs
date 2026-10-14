use num_complex::Complex64;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex as RustFftComplex;
use std::f64::consts::PI;
use std::fs;

pub const N_FFT: usize = 128;
pub const CP_LEN: usize = 9;

/// signed int16 little-endian, I и Q чередуются, заголовка нет.
pub fn read_file(filename: &str) -> Vec<Complex64> {
    let bytes = fs::read(filename).expect("не удалось прочитать pcm-файл");
    bytes
        .chunks_exact(4)
        .map(|c| {
            let i = i16::from_le_bytes([c[0], c[1]]) as f64;
            let q = i16::from_le_bytes([c[2], c[3]]) as f64;
            Complex64::new(i, q)
        })
        .collect()
}

/// Последовательность Задова-Чу, 62 элемента (3GPP TS 36.211, 6.11.1.1).
/// root: 25, 29, 34 для NID(2) = 0, 1, 2.
pub fn generate_pss(nid2: usize) -> Vec<Complex64> {
    const ROOT: [f64; 3] = [25.0, 29.0, 34.0];
    let u = ROOT[nid2];
    (0..62)
        .map(|n| {
            let n = n as f64;
            let phase = if n <= 30.0 {
                -PI * u * n * (n + 1.0) / 63.0
            } else {
                -PI * u * (n + 1.0) * (n + 2.0) / 63.0
            };
            Complex64::from_polar(1.0, phase)
        })
        .collect()
}

/// Индексы FFT-бинов для 62 центральных поднесущих (DC пропущена):
/// d(0..30) -> бины 97..127 (отрицательные частоты), d(31..61) -> бины 1..31.
fn subcarrier_bins() -> [usize; 62] {
    let mut bins = [0usize; 62];
    for n in 0..31 {
        bins[n] = N_FFT - 31 + n;
        bins[31 + n] = 1 + n;
    }
    bins
}

/// Один OFDM-символ без CP: 62 значения -> бины IFFT 128.
pub fn pss_to_time_domain(d_u: &[Complex64]) -> Vec<Complex64> {
    let mut freq = vec![Complex64::new(0.0, 0.0); N_FFT];
    for (n, &bin) in subcarrier_bins().iter().enumerate() {
        freq[bin] = d_u[n];
    }
    let mut buf: Vec<RustFftComplex<f64>> = freq
        .iter()
        .map(|c| RustFftComplex::new(c.re, c.im))
        .collect();
    FftPlanner::new().plan_fft_inverse(N_FFT).process(&mut buf);
    buf.iter()
        .map(|c| Complex64::new(c.re, c.im) / N_FFT as f64)
        .collect()
}

/// Нормированная взаимная корреляция |<p, s_k>| / (|p| |s_k|) для всех сдвигов k.
/// Окна с нулевой энергией дают 0 (в записи есть участки нулей -> иначе NaN).
pub fn correlate_all(pattern: &[Complex64], samples: &[Complex64]) -> Vec<f64> {
    let m = pattern.len();
    let p_norm = pattern.iter().map(|p| p.norm_sqr()).sum::<f64>().sqrt();
    (0..=samples.len() - m)
        .map(|k| {
            let w = &samples[k..k + m];
            let w_norm = w.iter().map(|s| s.norm_sqr()).sum::<f64>().sqrt();
            if w_norm == 0.0 {
                return 0.0;
            }
            let raw: Complex64 = pattern.iter().zip(w).map(|(p, s)| p.conj() * s).sum();
            raw.norm() / (p_norm * w_norm)
        })
        .collect()
}

/// Индекс и значение максимума.
pub fn argmax(v: &[f64]) -> (usize, f64) {
    v.iter()
        .copied()
        .enumerate()
        .fold((0, f64::MIN), |b, (i, x)| if x > b.1 { (i, x) } else { b })
}

/// Перебор NID(2) = 0..2. Возвращает (NID(2), индекс начала PSS, пик).
pub fn detect_pss(samples: &[Complex64]) -> (usize, usize, f64) {
    let mut best = (0, 0, f64::MIN);
    for nid2 in 0..3 {
        let p = pss_to_time_domain(&generate_pss(nid2));
        let (idx, val) = argmax(&correlate_all(&p, samples));
        println!("  NID2={nid2}: пик {val:.4} на отсчёте {idx}");
        if val > best.2 {
            best = (nid2, idx, val);
        }
    }
    best
}

/// m-последовательность длины 31: x(i+5) = sum x(i+t) mod 2, x(0..4) = 0,0,0,0,1; результат 1-2x.
fn m_seq(taps: &[usize]) -> [i8; 31] {
    let mut x = [0u8; 31];
    x[4] = 1;
    for i in 0..26 {
        x[i + 5] = taps.iter().map(|&t| x[i + t]).sum::<u8>() % 2;
    }
    let mut out = [0i8; 31];
    for i in 0..31 {
        out[i] = 1 - 2 * x[i] as i8;
    }
    out
}

/// Эталонная SSS d(0..61) для заданных NID(1), NID(2), subframe (0 или 5), 3GPP TS 36.211 6.11.2.
pub fn generate_sss(nid1: usize, nid2: usize, subframe5: bool) -> [f64; 62] {
    let s_t = m_seq(&[2, 0]); // x^5 + x^2 + 1
    let c_t = m_seq(&[3, 0]); // x^5 + x^3 + 1
    let z_t = m_seq(&[4, 2, 1, 0]); // x^5 + x^4 + x^2 + x + 1

    let qp = nid1 / 30;
    let q = (nid1 + qp * (qp + 1) / 2) / 30;
    let mp = nid1 + q * (q + 1) / 2;
    let m0 = mp % 31;
    let m1 = (m0 + mp / 31 + 1) % 31;

    let mut d = [0.0f64; 62];
    for n in 0..31 {
        let s0 = s_t[(n + m0) % 31] as f64;
        let s1 = s_t[(n + m1) % 31] as f64;
        let c0 = c_t[(n + nid2) % 31] as f64;
        let c1 = c_t[(n + nid2 + 3) % 31] as f64;
        let z0 = z_t[(n + m0 % 8) % 31] as f64;
        let z1 = z_t[(n + m1 % 8) % 31] as f64;
        if !subframe5 {
            d[2 * n] = s0 * c0;
            d[2 * n + 1] = s1 * c1 * z0;
        } else {
            d[2 * n] = s1 * c0;
            d[2 * n + 1] = s0 * c1 * z1;
        }
    }
    d
}

/// Берёт OFDM-символ SSS (он стоит ровно перед символом PSS, между ними CP PSS),
/// делает FFT и возвращает 62 центральные поднесущие.
pub fn extract_sss(pss_idx: usize, samples: &[Complex64]) -> Option<Vec<Complex64>> {
    let start = pss_idx.checked_sub(N_FFT + CP_LEN)?;
    let mut buf: Vec<RustFftComplex<f64>> = samples[start..start + N_FFT]
        .iter()
        .map(|c| RustFftComplex::new(c.re, c.im))
        .collect();
    FftPlanner::new().plan_fft_forward(N_FFT).process(&mut buf);
    Some(
        subcarrier_bins()
            .iter()
            .map(|&b| Complex64::new(buf[b].re, buf[b].im))
            .collect(),
    )
}

/// Перебор 168 NID(1) x 2 subframe. Возвращает (NID(1), subframe5, метрика 0..1).
pub fn detect_sss(rx: &[Complex64], nid2: usize) -> (usize, bool, f64) {
    let rx_norm = rx.iter().map(|r| r.norm_sqr()).sum::<f64>().sqrt();
    let mut best = (0, false, f64::MIN);
    for nid1 in 0..168 {
        for &sf5 in &[false, true] {
            let d = generate_sss(nid1, nid2, sf5);
            let corr: Complex64 = rx.iter().zip(d.iter()).map(|(r, &s)| r * s).sum();
            let metric = corr.norm() / (rx_norm * (62.0f64).sqrt());
            if metric > best.2 {
                best = (nid1, sf5, metric);
            }
        }
    }
    best
}
