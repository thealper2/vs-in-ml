//! Benchmark program: see docs/methodology.md for the command-line contract.
#[cfg(feature = "aligned-alloc")]
mod aligned_alloc;
mod algorithms;
mod data;
mod harness;
mod workloads;

use std::process::ExitCode;

fn main() -> ExitCode {
    match harness::Config::from_args(std::env::args().skip(1)).and_then(|cfg| workloads::run(&cfg)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
