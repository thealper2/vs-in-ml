//! Argument parsing, timing and the one-line JSON report.
use std::fs;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    /// Time the kernel and print samples.
    Bench,
    /// Run the kernel once and write its full output.
    Verify,
    /// Load the inputs and stop, as the memory and counter baseline.
    Load,
}

pub struct Config {
    pub algo: String,
    pub inputs: Vec<String>,
    /// Algorithm settings from `--params name=value,...`
    pub params: Vec<(String, f64)>,
    pub mode: Mode,
    pub warmup: usize,
    pub reps: usize,
    pub inner: usize,
    pub out: String,
}

impl Config {
    pub fn from_args(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut cfg = Config {
            algo: String::new(),
            inputs: Vec::new(),
            params: Vec::new(),
            mode: Mode::Bench,
            warmup: 3,
            reps: 10,
            inner: 1,
            out: String::new(),
        };
        while let Some(flag) = args.next() {
            let value = args.next().ok_or(format!("{flag} needs a value"))?;
            let count = || value.parse::<usize>().map_err(|e| format!("{flag}: {e}"));
            match flag.as_str() {
                "--algo" => cfg.algo = value,
                "--inputs" => cfg.inputs = value.split(',').map(str::to_owned).collect(),
                "--params" => cfg.params = value.split(',').map(parse_param).collect::<Result<_, _>>()?,
                "--warmup" => cfg.warmup = count()?,
                "--reps" => cfg.reps = count()?,
                "--inner" => cfg.inner = count()?,
                "--out" => cfg.out = value,
                "--mode" => {
                    cfg.mode = match value.as_str() {
                        "bench" => Mode::Bench,
                        "verify" => Mode::Verify,
                        "load" => Mode::Load,
                        _ => return Err(format!("unknown mode {value}")),
                    }
                }
                _ => return Err(format!("unknown flag {flag}")),
            }
        }
        if cfg.mode == Mode::Verify {
            (cfg.warmup, cfg.reps, cfg.inner) = (0, 1, 1);
        }
        if cfg.reps == 0 || cfg.inner == 0 {
            return Err("--reps and --inner must be at least 1".into());
        }
        Ok(cfg)
    }

    pub fn param(&self, name: &str) -> Result<f64, String> {
        let found = self.params.iter().find(|(key, _)| key == name);
        found.map(|(_, value)| *value).ok_or(format!("{} needs --params {name}=...", self.algo))
    }
}

fn parse_param(text: &str) -> Result<(String, f64), String> {
    let (name, value) = text.split_once('=').ok_or(format!("expected name=value, got {text}"))?;
    Ok((name.to_owned(), value.parse().map_err(|e| format!("{text}: {e}"))?))
}

#[derive(Default)]
pub struct Timing {
    pub samples_ns: Vec<u64>,
    pub wall_ns: u64,
    pub cpu_ns: u64,
}

/// Run `body` `inner` times per sample, after `warmup` unrecorded samples.
pub fn measure(cfg: &Config, mut body: impl FnMut()) -> Timing {
    for _ in 0..cfg.warmup * cfg.inner {
        body();
    }
    let mut samples_ns = Vec::with_capacity(cfg.reps);
    let cpu_start = cpu_ns();
    let wall_start = Instant::now();
    for _ in 0..cfg.reps {
        let start = Instant::now();
        for _ in 0..cfg.inner {
            body();
        }
        samples_ns.push(start.elapsed().as_nanos() as u64);
    }
    let wall_ns = wall_start.elapsed().as_nanos() as u64;
    Timing { samples_ns, wall_ns, cpu_ns: cpu_ns() - cpu_start }
}

/// CPU time of this thread, from the kernel scheduler.
/// A short sleep first makes the scheduler bring the counter up to date.
fn cpu_ns() -> u64 {
    std::thread::sleep(std::time::Duration::from_millis(1));
    let text = fs::read_to_string("/proc/self/schedstat").unwrap_or_default();
    text.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Forget the peak reached so far, so the loader's temporary buffers do not hide
/// what the kernel uses.
pub fn reset_peak_rss() {
    let _ = fs::write("/proc/self/clear_refs", "5");
}

/// Peak resident memory in KiB since `reset_peak_rss`.
pub fn peak_rss_kb() -> u64 {
    let text = fs::read_to_string("/proc/self/status").unwrap_or_default();
    text.lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|rest| rest.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}

/// FNV-1a over the 64-bit words of the output.
fn checksum(values: &[f64]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, v| (hash ^ v.to_bits()).wrapping_mul(0x100_0000_01b3))
}

pub fn report(load_ns: u64, timing: &Timing, output: &[f64]) {
    let peak = peak_rss_kb();
    let samples: Vec<String> = timing.samples_ns.iter().map(u64::to_string).collect();
    println!(
        "{{\"load_ns\":{load_ns},\"wall_ns\":{},\"cpu_ns\":{},\"peak_rss_kb\":{peak},\"checksum\":\"{:016x}\",\"samples_ns\":[{}]}}",
        timing.wall_ns,
        timing.cpu_ns,
        checksum(output),
        samples.join(",")
    );
}
