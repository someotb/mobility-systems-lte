use crate::utils::{detect_pss, detect_sss, extract_sss};

mod utils;

fn main() {
    let samples = utils::read_file("data/lte_pss_sss_pbch_iq_s16le.pcm");
    println!("Отсчётов: {}", samples.len());

    println!("1) Поиск PSS:");
    let (nid2, pss_idx, pss_peak) = detect_pss(&samples);
    println!("   => NID(2) = {nid2}, PSS начинается с отсчёта {pss_idx} (пик {pss_peak:.4})");

    println!("2) Поиск SSS (для каждого найденного PSS):");
    let mut result: Option<(usize, bool, f64)> = None;
    for &p in &[pss_idx] {
        let Some(rx) = extract_sss(p, &samples) else {
            continue;
        };
        let (nid1, sf5, metric) = detect_sss(&rx, nid2);
        println!(
            "   PSS@{p}: NID(1) = {nid1}, subframe {}, метрика {metric:.4}",
            if sf5 { 5 } else { 0 }
        );
        if result.map_or(true, |r| metric > r.2) {
            result = Some((nid1, sf5, metric));
        }
    }

    let (nid1, _, _) = result.expect("SSS не найден");
    println!("3) PCI = 3*{nid1} + {nid2} = {}", 3 * nid1 + nid2);
}
