//! WeView: replay raw ESP32 CSI packets through the single-link field model.
//!
//! Reads two JSONL files written by `scripts/wsl_udp_bridge.py --record`
//! (`{"t": unix_seconds, "hex": "<udp payload>"}` per line): an empty-room
//! calibration and a session to score. It calibrates a `FieldModel` the way
//! the sensing server does for one node (single link, every frame resampled
//! to the canonical 56 tones) and then, every `--step` seconds of packet time
//! in the session, scores the last 50 frames two ways:
//!
//! * `energy`: L2 residual of the window mean after the baseline and the
//!   environmental modes are removed. This is the server's fallback
//!   perturbation-energy rule; `energy_bound` is the bound the model learned.
//! * `fluct`: RMS distance of each frame's residual from the window's mean
//!   residual, i.e. frame-to-frame variation, which averaging hides.
//!   `fluct_bound` is the 95th percentile over the calibration's own 50-frame
//!   windows times 1.5 (the same margin the energy bound uses).
//!
//! Output is CSV on stdout: t (unix seconds, the end of the window), energy,
//! energy_bound, fluct, fluct_bound. A rule is applied by whoever reads the
//! CSV (`scripts/score_replay.py`), so one replay can be scored many ways.
//!
//! Optional filters (applied to both files), to test the stream problems in
//! docs/fork/csi-stream-findings.md:
//!   --width N        keep only frames with N I/Q pairs (e.g. 128)
//!   --rssi MIN:MAX   keep only frames whose header RSSI (dBm) is in range
//!
//! This is an offline analysis tool. It is not used by the sensing server.
//!
//! cargo run --release -p wifi-densepose-signal --example weview_replay_field_model -- \
//!     calibration.jsonl session.jsonl [--step 0.5] [--width 128] [--rssi -45:-10]

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader};

use wifi_densepose_signal::hardware_norm::HardwareNormalizer;
use wifi_densepose_signal::ruvsense::field_model::{FieldModel, FieldModelConfig};

const CSI_MAGIC: u32 = 0xC511_0001;
const WINDOW: usize = 50;
const MARGIN: f64 = 1.5;

struct Filter {
    width: Option<usize>,
    rssi: Option<(i32, i32)>,
}

struct Frame {
    t: f64,
    amps: Vec<f64>,
}

/// One ADR-018 CSI packet, parsed as the sensing server's `parse_esp32_frame`
/// does: 20-byte header, then int8 I/Q pairs; amplitude = sqrt(I^2 + Q^2).
/// Returns (I/Q pair count, RSSI, amplitudes).
fn parse(buf: &[u8]) -> Option<(usize, i32, Vec<f64>)> {
    if buf.len() < 20 || u32::from_le_bytes(buf[0..4].try_into().ok()?) != CSI_MAGIC {
        return None;
    }
    let n_pairs = buf[5] as usize * u16::from_le_bytes([buf[6], buf[7]]) as usize;
    if n_pairs == 0 || buf.len() < 20 + n_pairs * 2 {
        return None;
    }
    let raw = buf[16] as i8;
    // The server treats a positive RSSI byte as a missing sign.
    let rssi = if raw > 0 { -(raw as i32) } else { raw as i32 };
    let amps = (0..n_pairs)
        .map(|k| {
            let i = buf[20 + 2 * k] as i8 as f64;
            let q = buf[21 + 2 * k] as i8 as f64;
            (i * i + q * q).sqrt()
        })
        .collect();
    Some((n_pairs, rssi, amps))
}

fn read_frames(path: &str, filter: &Filter) -> Vec<Frame> {
    let reader = BufReader::new(File::open(path).unwrap_or_else(|e| panic!("{path}: {e}")));
    let (mut frames, mut other, mut filtered) = (Vec::new(), 0usize, 0usize);
    for line in reader.lines() {
        let line = line.expect("read line");
        let parsed = serde_json::from_str::<serde_json::Value>(&line).ok().and_then(|v| {
            let t = v["t"].as_f64()?;
            let hex = v["hex"].as_str()?;
            let bytes: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|i| hex.get(i..i + 2).and_then(|b| u8::from_str_radix(b, 16).ok()))
                .collect::<Option<_>>()?;
            parse(&bytes).map(|p| (t, p))
        });
        let Some((t, (width, rssi, amps))) = parsed else {
            other += 1;
            continue;
        };
        let width_ok = filter.width.map_or(true, |w| w == width);
        let rssi_ok = filter.rssi.map_or(true, |(lo, hi)| (lo..=hi).contains(&rssi));
        if width_ok && rssi_ok {
            frames.push(Frame { t, amps });
        } else {
            filtered += 1;
        }
    }
    eprintln!("{path}: {} frames kept, {filtered} filtered out, {other} other lines", frames.len());
    frames
}

fn mean(rows: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec![0.0; rows[0].len()];
    for row in rows {
        for (sum, value) in out.iter_mut().zip(row) {
            *sum += value;
        }
    }
    out.iter_mut().for_each(|v| *v /= rows.len() as f64);
    out
}

/// (energy of the window mean, residual fluctuation) for one window.
fn score(model: &FieldModel, frames: &[Vec<f64>]) -> Option<(f64, f64)> {
    let energy = model.extract_perturbation(&[mean(frames)]).ok()?.total_energy;
    let residuals: Vec<Vec<f64>> = frames
        .iter()
        .map(|f| model.extract_perturbation(&[f.clone()]).ok().map(|p| p.residuals[0].clone()))
        .collect::<Option<_>>()?;
    let centre = mean(&residuals);
    let total: f64 = residuals
        .iter()
        .map(|r| r.iter().zip(&centre).map(|(v, c)| (v - c) * (v - c)).sum::<f64>())
        .sum();
    Some((energy, (total / residuals.len() as f64).sqrt()))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut positional = Vec::new();
    let (mut step, mut filter) = (0.5_f64, Filter { width: None, rssi: None });
    let mut i = 1;
    while i < args.len() {
        let value = || args.get(i + 1).cloned().unwrap_or_else(|| panic!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--step" => step = value().parse().expect("--step seconds"),
            "--width" => filter.width = Some(value().parse().expect("--width pairs")),
            "--rssi" => {
                let v = value();
                let (lo, hi) = v.split_once(':').expect("--rssi MIN:MAX");
                filter.rssi = Some((lo.parse().expect("rssi min"), hi.parse().expect("rssi max")));
            }
            other => {
                positional.push(other.to_string());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    if positional.len() != 2 {
        eprintln!("usage: {} calibration.jsonl session.jsonl [--step S] [--width N] [--rssi MIN:MAX]", args[0]);
        std::process::exit(2);
    }
    let normalizer = HardwareNormalizer::new();
    let canonical = |f: &Frame| normalizer.resample_to_canonical(&f.amps);

    let calibration: Vec<Vec<f64>> = read_frames(&positional[0], &filter).iter().map(canonical).collect();
    let mut model = FieldModel::new(FieldModelConfig {
        n_links: 1,
        min_calibration_duration_s: 0.0,
        ..FieldModelConfig::default()
    })
    .expect("field model");
    for frame in &calibration {
        let _ = model.feed_calibration(&[frame.clone()]);
    }
    model.finalize_calibration(0, 0).expect("finalize calibration");
    let energy_bound = model.empty_room_residual_energy_threshold().unwrap_or(1.0).max(1.0);
    let mut empty: Vec<f64> = calibration
        .chunks_exact(WINDOW)
        .filter_map(|w| score(&model, w).map(|(_, f)| f))
        .filter(|f| f.is_finite())
        .collect();
    empty.sort_by(|a, b| a.total_cmp(b));
    let Some(p95) = empty.get((empty.len() * 95).div_ceil(100).saturating_sub(1)) else {
        eprintln!("calibration too short for a 50-frame window");
        std::process::exit(1);
    };
    let fluct_bound = p95 * MARGIN;
    eprintln!("energy_bound {energy_bound:.3}, fluct_bound {fluct_bound:.3} from {} windows", empty.len());

    let session = read_frames(&positional[1], &filter);
    let Some(start) = session.first().map(|f| f.t) else {
        eprintln!("session has no frames left");
        std::process::exit(1);
    };
    println!("t,energy,energy_bound,fluct,fluct_bound");
    let mut window: VecDeque<Vec<f64>> = VecDeque::with_capacity(WINDOW);
    let mut next = start + step;
    for frame in &session {
        while frame.t >= next {
            if window.len() == WINDOW {
                let frames: Vec<Vec<f64>> = window.iter().cloned().collect();
                if let Some((energy, fluct)) = score(&model, &frames) {
                    println!("{next:.2},{energy:.4},{energy_bound:.4},{fluct:.4},{fluct_bound:.4}");
                }
            }
            next += step;
        }
        if window.len() == WINDOW {
            window.pop_front();
        }
        window.push_back(canonical(frame));
    }
}
