//! Memory monitoring for benchmarks (Linux), cheap enough to leave on
//! during measurements.
//!
//! * This process: the kernel's exact peak resident set (`VmHWM`), read and
//!   reset per window (`/proc/self/clear_refs`), so each window's peak is
//!   exact without sampling.
//! * The machine: used and available memory from `/proc/meminfo` (which
//!   counts every process on it, e.g. MySQL or a masking server), sampled
//!   once a second by a background thread, since the kernel keeps no peak.
//!   One sample reads one small file: microseconds per second.
//!
//! A window runs from one [`take`] to the next. Elsewhere than Linux every
//! value is 0.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// How often the machine-wide sampler runs.
const SAMPLE_EVERY: Duration = Duration::from_secs(1);

struct Watch {
    /// Machine-wide: highest used and lowest available memory sampled in
    /// the current window, and over the whole run.
    window_peak_used_kb: AtomicU64,
    window_min_available_kb: AtomicU64,
    peak_used_kb: AtomicU64,
    min_available_kb: AtomicU64,
    /// This process's peak resident set over the whole run (the kernel's
    /// counter restarts every window).
    peak_rss_kb: AtomicU64,
    /// Serialises `take`, which reads then resets the kernel's counter.
    take: Mutex<()>,
}

static WATCH: OnceLock<Watch> = OnceLock::new();

/// Starts the machine-wide sampler (once per process; later calls do
/// nothing). Call it when the process starts, so the first window covers
/// everything since.
pub fn start() {
    WATCH.get_or_init(|| {
        let (used, avail) = machine_kb();
        let w = Watch {
            window_peak_used_kb: AtomicU64::new(used),
            window_min_available_kb: AtomicU64::new(avail),
            peak_used_kb: AtomicU64::new(used),
            min_available_kb: AtomicU64::new(avail),
            peak_rss_kb: AtomicU64::new(0),
            take: Mutex::new(()),
        };
        let _ = std::thread::Builder::new()
            .name("memwatch".into())
            .spawn(|| loop {
                std::thread::sleep(SAMPLE_EVERY);
                let w = WATCH.get().expect("initialised before the thread starts");
                let (used, avail) = machine_kb();
                w.window_peak_used_kb.fetch_max(used, Relaxed);
                w.window_min_available_kb.fetch_min(avail, Relaxed);
                w.peak_used_kb.fetch_max(used, Relaxed);
                w.min_available_kb.fetch_min(avail, Relaxed);
            });
        w
    });
}

/// Memory statistics since the previous call (or [`start`]), and starts a
/// new window. All in KiB:
///
/// * `rss_kb`: this process's resident set now;
/// * `window_peak_rss_kb`: its peak in the window (exact);
/// * `peak_rss_kb`: its peak over the whole run;
/// * `machine_total_kb`: the machine's memory;
/// * `machine_used_kb`: used now (total minus available);
/// * `window_peak_machine_used_kb`, `window_min_machine_available_kb`: the
///   extremes sampled in the window (and now);
/// * `peak_machine_used_kb`, `min_machine_available_kb`: over the run.
pub fn take() -> Vec<(String, u64)> {
    start();
    let w = WATCH.get().expect("started");
    let _g = w.take.lock().unwrap();
    let (rss, hwm) = process_kb();
    // Reset the kernel's peak to the current resident set for the next
    // window. If that fails (no permission), the window peak is the peak
    // since the process started.
    let _ = std::fs::write("/proc/self/clear_refs", "5");
    let peak_rss = w.peak_rss_kb.fetch_max(hwm, Relaxed).max(hwm);

    let (used, avail) = machine_kb();
    let window_used = w.window_peak_used_kb.swap(used, Relaxed).max(used);
    let window_avail = w.window_min_available_kb.swap(avail, Relaxed).min(avail);
    let peak_used = w.peak_used_kb.fetch_max(used, Relaxed).max(used);
    let min_avail = w.min_available_kb.fetch_min(avail, Relaxed).min(avail);
    vec![
        ("rss_kb".into(), rss),
        ("window_peak_rss_kb".into(), hwm),
        ("peak_rss_kb".into(), peak_rss),
        ("machine_total_kb".into(), used + avail),
        ("machine_used_kb".into(), used),
        ("window_peak_machine_used_kb".into(), window_used),
        ("window_min_machine_available_kb".into(), window_avail),
        ("peak_machine_used_kb".into(), peak_used),
        ("min_machine_available_kb".into(), min_avail),
    ]
}

/// Cumulative CPU counters, for CPU use over an interval (two readings);
/// reading them resets nothing (unlike [`take`]). In clock ticks, over all
/// cores:
///
/// * `machine_cpu_busy_ticks`, `machine_cpu_total_ticks`: the machine
///   (`/proc/stat`; busy excludes idle and iowait), every process on it
///   included (e.g. MySQL or a masking server);
/// * `process_cpu_ticks`: this process (user plus system);
/// * `cpus`: the machine's cores.
///
/// Busy percent of the machine over an interval is the busy delta over
/// the total delta; this process's is its delta over the total delta.
pub fn cpu_counters() -> Vec<(String, u64)> {
    let stat = std::fs::read_to_string("/proc/stat").unwrap_or_default();
    let v: Vec<u64> = stat
        .lines()
        .next()
        .unwrap_or("")
        .split_whitespace()
        .skip(1)
        .filter_map(|x| x.parse().ok())
        .collect();
    let total: u64 = v.iter().take(8).sum();
    let idle = v.get(3).copied().unwrap_or(0) + v.get(4).copied().unwrap_or(0);
    // /proc/self/stat: fields after the command name's closing parenthesis
    // start at field 3; utime and stime are fields 14 and 15.
    let own = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let after = own.rsplit_once(')').map(|(_, r)| r).unwrap_or("");
    let f: Vec<u64> = after
        .split_whitespace()
        .map(|x| x.parse().unwrap_or(0))
        .collect();
    let process = f.get(11).copied().unwrap_or(0) + f.get(12).copied().unwrap_or(0);
    let cpus = std::thread::available_parallelism().map_or(0, |n| n.get() as u64);
    vec![
        ("machine_cpu_busy_ticks".into(), total.saturating_sub(idle)),
        ("machine_cpu_total_ticks".into(), total),
        ("process_cpu_ticks".into(), process),
        ("cpus".into(), cpus),
    ]
}

/// This process's resident set and its peak (`VmHWM`), in KiB.
fn process_kb() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    (field(&status, "VmRSS:"), field(&status, "VmHWM:"))
}

/// The machine's used (total minus available) and available memory, in KiB.
fn machine_kb() -> (u64, u64) {
    let info = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let (total, avail) = (field(&info, "MemTotal:"), field(&info, "MemAvailable:"));
    (total.saturating_sub(avail), avail)
}

fn field(text: &str, name: &str) -> u64 {
    text.lines()
        .find_map(|l| l.strip_prefix(name))
        .and_then(|r| r.split_whitespace().next())
        .and_then(|kb| kb.parse().ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_see_a_peak_once() {
        let get = |s: &[(String, u64)], k: &str| s.iter().find(|(n, _)| n == k).unwrap().1;
        take();
        let before = get(&take(), "rss_kb");
        // Touch 64 MiB, then free it.
        let big = vec![1u8; 64 << 20];
        std::hint::black_box(&big);
        drop(big);
        let s = take();
        if cfg!(target_os = "linux") {
            assert!(get(&s, "window_peak_rss_kb") >= before + (60 << 10));
            assert!(get(&s, "peak_rss_kb") >= get(&s, "window_peak_rss_kb"));
            assert!(get(&s, "machine_total_kb") > 0);
            // The next window starts from the current resident set.
            let next = take();
            assert!(get(&next, "window_peak_rss_kb") < get(&s, "window_peak_rss_kb"));
        }
    }
}
