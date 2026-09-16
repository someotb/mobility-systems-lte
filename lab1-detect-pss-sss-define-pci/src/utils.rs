use num_complex::Complex64;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex as RustFftComplex;
use std::fs;

pub enum Nid2 {
    Zero,
    One,
    Two,
}

pub fn read_file(filename: &str) -> Vec<Complex64> {
    let bytes = fs::read(filename).unwrap();
    let mut samples: Vec<Complex64> = Vec::new();
    for chunk in bytes.chunks(4) {
        let i = i16::from_le_bytes([chunk[0], chunk[1]]) as f64;
        let q = i16::from_le_bytes([chunk[2], chunk[3]]) as f64;
        samples.push(Complex64::new(i, q));
    }
    samples
}

pub fn generate_pss(nid: Nid2) -> Vec<Complex64> {
    let root_index: [i32; 3] = [25, 29, 34];
    let mut phase: f64;
    let mut d_u: Vec<Complex64> = Vec::new();
    let idx = match nid {
        Nid2::Zero => 0,
        Nid2::One => 1,
        Nid2::Two => 2,
    };
    for n in 0..=61 {
        let u = root_index[idx];
        if n <= 30 {
            phase = -std::f64::consts::PI * (u as f64) * (n as f64) * ((n + 1) as f64) / 63.0;
        } else {
            phase = -std::f64::consts::PI * (u as f64) * ((n + 1) as f64) * ((n + 2) as f64) / 63.0;
        }
        let d = Complex64::new(0.0, phase).exp();
        d_u.push(d);
    }
    d_u
}

pub fn correlator(pattern: &[Complex64], samples: &[Complex64]) -> (usize, f64) {
    let m = pattern.len();
    assert!(samples.len() >= m, "samples shorter than pattern");

    let pattern_norm: f64 = pattern.iter().map(|p| p.norm_sqr()).sum::<f64>().sqrt();

    let correlations: Vec<f64> = (0..=samples.len() - m)
        .map(|k| {
            let window = &samples[k..k + m];

            let raw: Complex64 = pattern
                .iter()
                .zip(window.iter())
                .map(|(p, s)| p.conj() * s)
                .sum();

            let window_norm: f64 = window.iter().map(|s| s.norm_sqr()).sum::<f64>().sqrt();

            raw.norm() / (pattern_norm * window_norm)
        })
        .collect();

    let (peak_idx, &peak_val) = correlations
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_nan())
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .unwrap();

    (peak_idx, peak_val)
}

pub fn pss_to_time_domain(d_u: &[Complex64]) -> Vec<Complex64> {
    const N: usize = 128;
    let mut freq_domain = vec![Complex64::new(0.0, 0.0); N];

    for (i, &val) in d_u[31..62].iter().enumerate() {
        freq_domain[1 + i] = val;
    }

    for (i, &val) in d_u[0..31].iter().enumerate() {
        freq_domain[97 + i] = val;
    }

    let mut buffer: Vec<RustFftComplex<f64>> = freq_domain
        .iter()
        .map(|c| RustFftComplex::new(c.re, c.im))
        .collect();

    let mut planner = FftPlanner::new();
    let ifft = planner.plan_fft_inverse(N);
    ifft.process(&mut buffer);

    buffer
        .iter()
        .map(|c| Complex64::new(c.re, c.im) / (N as f64))
        .collect()
}
