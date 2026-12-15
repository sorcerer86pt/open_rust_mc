// SPDX-License-Identifier: MIT
//! ν̄ A/B: host `NuBarTable::lookup` vs the CubeCL device ν̄(E) and
//! ν̄_d(E) lookups, plus the delayed-neutron spectrum sampler against
//! `physics::collision::sample_delayed_energy` — `--features cuda`.
//!
//! The lookups are deterministic lin-lin interpolation over the same
//! table, so they must agree to rounding. The delayed sampler is
//! stochastic; its mean and variance are compared within MC noise.
#![cfg(feature = "cuda")]

use std::path::PathBuf;

use open_rust_mc::geometry::scene_io;
use open_rust_mc::gpu_ce_cubecl as ce;
use open_rust_mc::physics::collision::sample_delayed_energy;
use open_rust_mc::transport::material_resolve;
use open_rust_mc::transport::nuclides::NuclideLibrary;
use open_rust_mc::transport::rng::Rng;

fn bench_dir() -> PathBuf {
    let mut p: PathBuf = env!("CARGO_MANIFEST_DIR").into();
    while p.parent().is_some() && !p.join("bench/icsbep").is_dir() {
        p = p.parent().unwrap().to_path_buf();
    }
    p.join("bench/icsbep")
}

fn data_dir() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("ICSBEP_DATA_DIR") {
        return Some(PathBuf::from(v));
    }
    open_rust_mc::data_paths::discover_neutron_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}

fn mean_var(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, var)
}

fn cuda_device() -> Option<cubecl::Device> {
    std::panic::catch_unwind(|| {
        let d = cubecl::Device::Cuda(cubecl::cuda::CudaDevice::default());
        let _ = d.client();
        d
    })
    .ok()
}

#[test]
fn cubecl_ce_nu_lookup_matches_host() {
    let Some(dd) = data_dir() else {
        eprintln!("no data dir — skipping ν̄ A/B");
        return;
    };
    let Some(device) = cuda_device() else {
        eprintln!("no CUDA device — skipping ν̄ A/B");
        return;
    };
    let lib = NuclideLibrary::from_data_dir(&dd);

    // Log-spaced sweep over the full transport range.
    let sweep: Vec<f64> = (0..=240)
        .map(|i| 1e-5 * 10f64.powf(i as f64 * 12.3 / 240.0))
        .collect();

    let mut checked_tot = 0usize;
    let mut checked_del = 0usize;
    let mut worst = 0.0f64;

    for case in ["heu-comp-inter-003_case-1.json", "pu-met-fast-001.json"] {
        let path = bench_dir().join(case);
        if !path.exists() {
            eprintln!("{case} missing — skipping it");
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let loaded = scene_io::load_scene_from_json(&v.get("scene").unwrap().to_string()).unwrap();
        let resolved = match material_resolve::resolve_materials(&loaded.materials, &lib, 5) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("{case}: resolve failed ({e:?}) — skipping it");
                continue;
            }
        };
        let kernels = &resolved.provider.nuclides;
        let nucs = ce::extract_ce(kernels);

        // Probe every nuclide at the sweep energies and at each of its
        // own table points (exact-hit and clamp paths).
        let mut ni = Vec::new();
        let mut es = Vec::new();
        for (i, n) in nucs.iter().enumerate() {
            for &e in sweep.iter().chain(&n.nu_e).chain(&n.dnu_e) {
                ni.push(i as u32);
                es.push(e);
            }
        }
        let (tot, del) = ce::nu_lookup_gpu(&device, &nucs, &ni, &es);

        for k in 0..es.len() {
            let i = ni[k] as usize;
            let e = es[k];
            let kn = &kernels[i];
            let want_tot = match kn.nu_bar_table.as_ref() {
                Some(t) if !t.energies.is_empty() => t.lookup(e),
                _ => kn.nu_bar_const,
            };
            let want_del = match kn.delayed_nu_bar_table.as_ref() {
                Some(t) if !t.energies.is_empty() => t.lookup(e),
                _ => 0.0,
            };
            let rt = (tot[k] - want_tot).abs() / want_tot.abs().max(1e-30);
            let rd = (del[k] - want_del).abs() / want_del.abs().max(1e-30);
            assert!(
                rt < 1e-12,
                "{case} nuclide {i} E={e:.6e}: ν̄ device={} host={want_tot}",
                tot[k]
            );
            assert!(
                want_del == 0.0 && del[k] == 0.0 || rd < 1e-12,
                "{case} nuclide {i} E={e:.6e}: ν̄_d device={} host={want_del}",
                del[k]
            );
            worst = worst.max(rt).max(if want_del == 0.0 { 0.0 } else { rd });
            if want_tot > 0.0 {
                checked_tot += 1;
            }
            if want_del > 0.0 {
                checked_del += 1;
            }
        }
        let with_tab = nucs.iter().filter(|n| !n.nu_e.is_empty()).count();
        let with_del = nucs.iter().filter(|n| !n.dnu_e.is_empty()).count();
        eprintln!(
            "{case}: {} nuclides, {with_tab} with ν̄(E), {with_del} with ν̄_d(E), {} probes",
            nucs.len(),
            es.len()
        );
    }

    eprintln!(
        "ν̄ A/B: {checked_tot} total and {checked_del} delayed nonzero probes, worst rel Δ = {worst:.3e}"
    );
    assert!(checked_tot > 100, "too few ν̄ comparisons");
    assert!(checked_del > 100, "too few ν̄_d comparisons");
}

#[test]
fn cubecl_ce_delayed_spectrum_matches_cpu() {
    let Some(device) = cuda_device() else {
        eprintln!("no CUDA device — skipping delayed-spectrum A/B");
        return;
    };
    let n = 400_000usize;
    let mut rng = Rng::new(0xDE1A_7ED0, 7);
    let cpu: Vec<f64> = (0..n).map(|_| sample_delayed_energy(&mut rng)).collect();
    let seeds: Vec<(u64, u64)> = (0..n)
        .map(|i| (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1), 0xD1B5))
        .collect();
    let gpu = ce::sample_delayed_gpu(&device, &seeds);
    assert!(
        gpu.iter().all(|e| *e > 0.0 && e.is_finite()),
        "non-positive delayed energy"
    );

    let (cm, cv) = mean_var(&cpu);
    let (gm, gv) = mean_var(&gpu);
    let se = ((cv + gv) / n as f64).sqrt();
    eprintln!(
        "delayed χ: mean CPU={cm:.5e} GPU={gm:.5e} (Δ/σ = {:.2}); var CPU={cv:.4e} GPU={gv:.4e}",
        (cm - gm) / se
    );
    assert!(
        (cm - gm).abs() < 5.0 * se,
        "delayed mean CPU={cm:.5e} GPU={gm:.5e}, σ={se:.3e}"
    );
    assert!(
        (cv - gv).abs() / cv < 0.02,
        "delayed variance CPU={cv:.4e} GPU={gv:.4e}"
    );
}
