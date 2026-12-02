//! Offline inspection of one bounded public WebSocket frame.

use crate::{Result, binance_public, paradex_public};
use hedger_core::Source;
use serde_json::Value;
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, Read};
use std::path::PathBuf;

const MAX_FRAME_BYTES: u64 = 2 * 1024 * 1024;

pub(crate) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let mut source = None;
    let mut input = None;
    let mut format = None;
    while let Some(flag) = args.next() {
        let slot = match flag.to_str() {
            Some("--source") => &mut source,
            Some("--input") => &mut input,
            Some("--format") => &mut format,
            _ => {
                return Err(
                    format!("unknown decode-frame argument {}", flag.to_string_lossy()).into(),
                );
            }
        };
        if slot.is_some() {
            return Err(
                format!("duplicate decode-frame argument {}", flag.to_string_lossy()).into(),
            );
        }
        *slot = Some(
            args.next()
                .ok_or("decode-frame argument requires a value")?,
        );
    }
    let source = source
        .as_deref()
        .and_then(|value| value.to_str())
        .and_then(Source::parse)
        .ok_or("--source must be a known public source")?;
    let input = input.map(PathBuf::from).ok_or("--input is required")?;
    let format = match format.as_deref().and_then(|value| value.to_str()) {
        None | Some("text") => "text",
        Some("binary") => "binary",
        _ => return Err("--format must be text or binary".into()),
    };
    let bytes = read_frame(&input)?;
    let observation = decode(source, format, &bytes)?;
    serde_json::to_writer(io::stdout().lock(), &observation)?;
    println!();
    Ok(())
}

fn read_frame(path: &PathBuf) -> Result<Vec<u8>> {
    let mut input = File::open(path)?.take(MAX_FRAME_BYTES + 1);
    let mut bytes = Vec::new();
    input.read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_FRAME_BYTES {
        return Err("public frame exceeds 2 MiB".into());
    }
    Ok(bytes)
}

fn decode(source: Source, format: &str, bytes: &[u8]) -> Result<Value> {
    match (source, format) {
        (Source::Paradex, "binary") => {
            paradex_public::decode_paradex_frame(bytes).map_err(|error| error.to_string().into())
        }
        (Source::Paradex, "text") => {
            let raw = std::str::from_utf8(bytes)?;
            paradex_public::decode_paradex_control(raw).map_err(|error| error.to_string().into())
        }
        (Source::ThalexTestnet, "text") => {
            let raw = std::str::from_utf8(bytes)?;
            crate::thalex_public::decode(raw, &mut 0).map_err(|error| error.name().into())
        }
        (_, "text") => {
            let raw = std::str::from_utf8(bytes)?;
            binance_public::decode_binance_frame(raw, source)
                .map_err(|error| error.to_string().into())
        }
        _ => Err("Binance and Thalex public streams require text frames".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_binary_binance_without_fallback() {
        assert!(decode(Source::BinanceSpot, "binary", b"{}").is_err());
    }

    #[test]
    fn rejects_invalid_utf8_text_frame() {
        assert!(decode(Source::Paradex, "text", &[0xff]).is_err());
    }
}
