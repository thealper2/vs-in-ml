//! Reader and writer for the BMLD binary format (see datasets/generate.py).
use std::fs;

const HEADER_LEN: usize = 32;

/// Dense row-major matrix. A vector is a matrix with one row.
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<f64>,
}

fn u32_at(raw: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(raw[at..at + 4].try_into().expect("4 bytes"))
}

fn u64_at(raw: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(raw[at..at + 8].try_into().expect("8 bytes"))
}

pub fn read_matrix(path: &str) -> Result<Matrix, String> {
    let raw = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if raw.len() < HEADER_LEN || &raw[..4] != b"BMLD" {
        return Err(format!("{path}: not a BMLD file"));
    }
    if u32_at(&raw, 4) != 1 || u32_at(&raw, 8) != 0 {
        return Err(format!("{path}: unsupported version or dtype"));
    }
    let (rows, cols) = (u64_at(&raw, 16) as usize, u64_at(&raw, 24) as usize);
    if raw.len() != HEADER_LEN + rows * cols * 8 {
        return Err(format!("{path}: payload size does not match its header"));
    }
    let values = raw[HEADER_LEN..]
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")))
        .collect();
    Ok(Matrix { rows, cols, values })
}

pub fn write_vector(path: &str, values: &[f64]) -> Result<(), String> {
    let mut raw = Vec::with_capacity(HEADER_LEN + values.len() * 8);
    raw.extend_from_slice(b"BMLD");
    for word in [1u32, 0, 0] {
        raw.extend_from_slice(&word.to_le_bytes());
    }
    for word in [1u64, values.len() as u64] {
        raw.extend_from_slice(&word.to_le_bytes());
    }
    for v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, raw).map_err(|e| format!("{path}: {e}"))
}
