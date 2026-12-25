//! Compare two portable checkpoints offline.
use std::{
    env,
    error::Error,
    fs::File,
    io::{self, Read, Write},
    path::Path,
    process::ExitCode,
};

use krisix::wire::WireLimits;
use krisix_cook::{
    diff::{DiffOptions, diff_checkpoints},
    extract_debug_symbols,
};

const USAGE: &str = "Usage: krisix_diff <left.krisixcp> <right.krisixcp> [--bundle <asset.krisixbn>] [--max-diffs <N>]";

fn read(path: &Path, limits: &WireLimits) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| file.take(limits.max_bytes + 1).read_to_end(&mut bytes))
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    Ok(bytes)
}

fn run() -> Result<bool, Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let left = args.next().ok_or(USAGE)?;
    let right = args.next().ok_or(USAGE)?;
    let mut bundle = None;
    let mut max_diffs = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(USAGE)?;
        match flag.to_str() {
            Some("--bundle") if bundle.is_none() => bundle = Some(value),
            Some("--max-diffs") if max_diffs.is_none() => {
                max_diffs = Some(value.to_str().ok_or(USAGE)?.parse().map_err(|_| USAGE)?);
            }
            _ => return Err(USAGE.into()),
        }
    }
    let limits = WireLimits::default();
    let mut options = DiffOptions::new();
    if let Some(n) = max_diffs {
        options.max_entries_per_section = n;
    }
    let symbols = if let Some(path) = bundle {
        let bytes = read(path.as_ref(), &limits)?;
        let table = extract_debug_symbols(&bytes, &limits)?;
        options = options.with_grid_bundle(&bytes, &limits)?;
        table
    } else {
        None
    };
    let left = read(left.as_ref(), &limits)?;
    let right = read(right.as_ref(), &limits)?;
    let diff = diff_checkpoints(&left, &right, &limits, symbols.as_ref(), options)?;
    io::stdout()
        .lock()
        .write_all(diff.format_report().as_bytes())?;
    Ok(diff.is_identical())
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("krisix_diff: {error}");
            ExitCode::from(2)
        }
    }
}
