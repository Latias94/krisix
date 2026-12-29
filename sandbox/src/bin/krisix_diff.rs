//! Compare two Wire v1 checkpoints offline.
#![forbid(unsafe_code)]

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
    DecodeOptions, decode_bundle,
    diff::{DiffOptions, diff_checkpoints},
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
    let _fp = krisix::prelude::DeterministicFpGuard::enter();
    let limits = WireLimits::default();
    let mut options = DiffOptions::new();
    if let Some(n) = max_diffs {
        options.max_entries_per_section = n;
        options.max_total_entries = options.max_total_entries.max(n);
    }
    let (symbols, options) = if let Some(path) = bundle {
        let bytes = read(path.as_ref(), &limits)?;
        // Validate logical geometry without allocating runtime tile pages.
        let decode = DecodeOptions::new()
            .with_spatial(krisix_spatial::FieldLayoutSkew(0), u32::MAX as usize - 1);
        let decoded = decode_bundle(&bytes, &limits, decode)?;
        let mut opts = decoded.diff_options()?;
        if let Some(n) = max_diffs {
            opts.max_entries_per_section = n;
            opts.max_total_entries = opts.max_total_entries.max(n);
        }
        (decoded.symbols, opts)
    } else {
        (None, options)
    };
    let left = read(left.as_ref(), &limits)?;
    let right = read(right.as_ref(), &limits)?;
    let report = diff_checkpoints(&left, &right, &limits, symbols.as_deref(), options)?;
    write!(io::stdout().lock(), "{report}")?;
    Ok(report.is_identical())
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
