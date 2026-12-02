//! Bounded streaming validation of the writer's closed capture format.

use crate::normalize::normalize;
use hedger_core::Event;
use serde::Deserialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

const MAX_LINE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_METADATA_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Deserialize)]
struct Manifest {
    capture_schema_version: u64,
    book_units: Option<Value>,
}

#[derive(Deserialize)]
struct Status {
    closed: bool,
    failed: bool,
    durable_records: u64,
    durable_bytes: u64,
}

pub(crate) struct Capture {
    pub(crate) directory: PathBuf,
    pub(crate) durable_records: u64,
    pub(crate) durable_bytes: u64,
    pub(crate) manifest_sha256: String,
    pub(crate) book_units: Option<Value>,
    segments: Vec<PathBuf>,
}

impl Capture {
    pub(crate) fn open(directory: &Path) -> io::Result<Self> {
        let directory = directory.canonicalize()?;
        let manifest_path = directory.join("manifest.json");
        let bytes = read_input(&manifest_path)?;
        let manifest: Manifest =
            serde_json::from_slice(&bytes).map_err(|error| invalid_data(&manifest_path, error))?;
        if manifest.capture_schema_version != 1 {
            return Err(invalid_data(&manifest_path, "unsupported capture schema"));
        }
        let manifest_sha256 = format!("{:x}", Sha256::digest(bytes));

        let status_path = directory.join("status.json");
        let status: Status = serde_json::from_slice(&read_input(&status_path)?)
            .map_err(|error| invalid_data(&status_path, error))?;
        if !status.closed || status.failed {
            return Err(invalid_data(
                &status_path,
                "capture must be healthy and closed",
            ));
        }
        if status.durable_records == 0 || status.durable_bytes == 0 {
            return Err(invalid_data(
                &status_path,
                "expected positive durable totals",
            ));
        }
        let mut segments = Vec::new();
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            let name = entry.file_name();
            if name
                .to_str()
                .is_some_and(|name| name.starts_with("records-") && name.ends_with(".ndjson"))
            {
                segments.push(entry.path());
            }
        }
        segments.sort_unstable();

        Ok(Self {
            directory,
            durable_records: status.durable_records,
            durable_bytes: status.durable_bytes,
            manifest_sha256,
            book_units: manifest.book_units,
            segments,
        })
    }

    #[cfg(test)]
    pub(crate) fn visit<E>(
        &self,
        mut visit: impl FnMut(u64, Event) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<io::Error>,
    {
        self.visit_records(None, |sequence, event, _| visit(sequence, event))
    }

    pub(crate) fn visit_with_row<E>(
        &self,
        visit: impl FnMut(u64, Event, &Map<String, Value>) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<io::Error>,
    {
        self.visit_records(None, visit)
    }

    pub(crate) fn visit_with_digest<E>(
        &self,
        mut visit: impl FnMut(u64, Event) -> Result<(), E>,
    ) -> Result<String, E>
    where
        E: From<io::Error>,
    {
        let mut digest = Sha256::new();
        self.visit_records(Some(&mut digest), |sequence, event, _| {
            visit(sequence, event)
        })?;
        Ok(format!("{:x}", digest.finalize()))
    }

    fn visit_records<E>(
        &self,
        mut digest: Option<&mut Sha256>,
        mut visit: impl FnMut(u64, Event, &Map<String, Value>) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<io::Error>,
    {
        let mut bytes = 0;
        let mut sequence = 0u64;
        let mut buffer = Vec::new();
        for segment in &self.segments {
            let mut reader = BufReader::new(open_regular(segment)?);
            let mut line_number = 1u64;
            loop {
                let remaining = self.durable_bytes - bytes;
                let limit = remaining.min(MAX_LINE_BYTES) + 1;
                let size = read_line(&mut reader, &mut buffer, limit)
                    .map_err(|error| invalid_data(segment, error))?
                    as u64;
                if size == 0 {
                    break;
                }
                let invalid = |reason: &str| {
                    invalid_data(segment, format_args!("line {line_number}: {reason}"))
                };
                if size > MAX_LINE_BYTES {
                    return Err(invalid("capture record exceeds the 8 MiB line limit").into());
                }
                if size > remaining || sequence == self.durable_records {
                    return Err(invalid("capture data exceeds durable totals").into());
                }
                if !buffer.ends_with(b"\n") {
                    return Err(invalid("unterminated capture record").into());
                }

                sequence += 1;
                let (row, event) =
                    decode_line(&buffer, sequence).map_err(|reason| invalid(&reason))?;
                if let Some(digest) = digest.as_deref_mut() {
                    digest.update(&buffer);
                }
                bytes += size;
                line_number += 1;
                visit(sequence, event, &row)?;
            }
        }
        if (sequence, bytes) != (self.durable_records, self.durable_bytes) {
            return Err(invalid_data(
                &self.directory,
                format_args!(
                    "capture disagrees with durable totals: found {sequence} records and {bytes} bytes, expected {} records and {} bytes",
                    self.durable_records, self.durable_bytes
                ),
            ).into());
        }
        Ok(())
    }
}

fn read_line(reader: &mut impl BufRead, buffer: &mut Vec<u8>, limit: u64) -> io::Result<usize> {
    buffer.clear();
    reader.take(limit).read_until(b'\n', buffer)
}

fn decode_line(line: &[u8], sequence: u64) -> Result<(Map<String, Value>, Event), String> {
    let row: Value =
        serde_json::from_slice(line).map_err(|error| format!("invalid JSON: {error}"))?;
    let Value::Object(record) = row else {
        return Err("expected a capture object".into());
    };
    if record.get("capture_sequence").and_then(Value::as_u64) != Some(sequence) {
        return Err(format!(
            "capture sequence discontinuity: expected integer {sequence}"
        ));
    }
    if record
        .get("capture_schema_version")
        .is_some_and(|version| version.as_u64() != Some(1))
    {
        return Err("unsupported record schema".into());
    }
    if record.get("kind").and_then(Value::as_str) == Some("run_end")
        && record.get("outcome").and_then(Value::as_str) == Some("failed")
    {
        return Err("capture run reported a failure".into());
    }
    let event = normalize(&record, sequence)?;
    Ok((record, event))
}

pub(crate) fn read_input(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    open_regular(path)?
        .take(MAX_METADATA_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_METADATA_BYTES {
        return Err(invalid_data(
            path,
            "JSON input exceeds the 2 MiB metadata limit",
        ));
    }
    Ok(bytes)
}

fn open_regular(path: &Path) -> io::Result<File> {
    let metadata = path
        .symlink_metadata()
        .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", path.display())))?;
    if !metadata.is_file() {
        return Err(invalid_data(path, "expected a regular file"));
    }
    File::open(path)
        .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", path.display())))
}

fn invalid_data(path: &Path, error: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{}: {error}", path.display()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use hedger_core::Payload;
    use serde_json::json;
    use std::io::Cursor;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
    const LINE: &[u8] = b"{\"capture_sequence\":1,\"received_monotonic_ns\":2}\n";
    const SEGMENT: &str = "records-00000000000000000001.ndjson";

    struct TestCapture(PathBuf);

    impl TestCapture {
        fn create(data: &[u8], count: u64, bytes: u64) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("paradex-capture-{}-{id}", std::process::id()));
            fs::create_dir(&path).unwrap();
            fs::write(
                path.join("manifest.json"),
                b"{\"capture_schema_version\":1}",
            )
            .unwrap();
            fs::write(
                path.join("status.json"),
                format!("{{\"closed\":true,\"failed\":false,\"durable_records\":{count},\"durable_bytes\":{bytes}}}"),
            ).unwrap();
            fs::write(path.join(SEGMENT), data).unwrap();
            Self(path)
        }

        fn capture(&self) -> Capture {
            Capture::open(&self.0).unwrap()
        }

        fn scan(&self) -> io::Result<()> {
            self.capture().visit(|_, _| Ok(()))
        }
    }

    impl Drop for TestCapture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn scans_closed_healthy_capture() {
        let file = TestCapture::create(LINE, 1, LINE.len() as u64);
        let mut sequences = Vec::new();
        file.capture()
            .visit::<io::Error>(|sequence, _| {
                sequences.push(sequence);
                Ok(())
            })
            .unwrap();
        assert_eq!(sequences, [1]);
    }

    #[test]
    fn record_digest_distinguishes_equal_size_captures_with_identical_manifests() {
        let different_line = b"{\"capture_sequence\":1,\"received_monotonic_ns\":3}\n";
        let capture = TestCapture::create(LINE, 1, LINE.len() as u64);
        let different = TestCapture::create(different_line, 1, different_line.len() as u64);
        let (capture, different) = (capture.capture(), different.capture());
        assert_eq!(capture.manifest_sha256, different.manifest_sha256);
        assert_eq!(capture.durable_bytes, different.durable_bytes);
        let digest = |capture: &Capture| {
            capture
                .visit_with_digest::<io::Error>(|_, _| Ok(()))
                .unwrap()
        };
        assert_ne!(digest(&capture), digest(&different));
    }

    #[test]
    fn record_digest_covers_raw_bytes_in_segment_order() {
        let second = b" { \"capture_sequence\":2,\"received_monotonic_ns\":3 }\n";
        let file = TestCapture::create(LINE, 2, (LINE.len() + second.len()) as u64);
        fs::write(file.0.join("records-00000000000000000002.ndjson"), second).unwrap();
        let actual = file
            .capture()
            .visit_with_digest::<io::Error>(|_, _| Ok(()))
            .unwrap();
        let expected = format!("{:x}", Sha256::digest([LINE, second].concat()));
        assert_eq!(actual, expected);
    }

    #[test]
    fn rejects_unsupported_manifest_version() {
        let file = TestCapture::create(LINE, 1, LINE.len() as u64);
        fs::write(
            file.0.join("manifest.json"),
            b"{\"capture_schema_version\":2}",
        )
        .unwrap();
        assert!(Capture::open(&file.0).is_err());
    }

    #[test]
    fn rejects_unhealthy_or_invalid_status() {
        let file = TestCapture::create(LINE, 1, LINE.len() as u64);
        for status in [
            r#"{"closed":false,"failed":false,"durable_records":1,"durable_bytes":10}"#,
            r#"{"closed":true,"failed":true,"durable_records":1,"durable_bytes":10}"#,
            r#"{"closed":true,"failed":false,"durable_records":true,"durable_bytes":10}"#,
            r#"{"closed":true,"failed":false,"durable_records":0,"durable_bytes":10}"#,
        ] {
            fs::write(file.0.join("status.json"), status).unwrap();
            assert!(Capture::open(&file.0).is_err(), "{status}");
        }
    }

    #[test]
    fn rejects_noncontiguous_sequences_and_invalid_receipt_clock() {
        for (line, reason) in [
            (
                b"{\"capture_sequence\":2,\"received_at_ns\":1}\n".as_slice(),
                "discontinuity",
            ),
            (
                b"{\"capture_sequence\":1,\"received_at_ns\":true}\n".as_slice(),
                "invalid UTC",
            ),
        ] {
            let file = TestCapture::create(line, 1, line.len() as u64);
            assert!(file.scan().unwrap_err().to_string().contains(reason));
        }
    }

    #[test]
    fn rejects_mismatched_durable_totals() {
        for (records, bytes) in [(2, LINE.len() as u64), (1, LINE.len() as u64 + 1), (1, 2)] {
            let file = TestCapture::create(LINE, records, bytes);
            assert!(
                file.scan()
                    .unwrap_err()
                    .to_string()
                    .contains("durable totals")
            );
        }
    }

    #[test]
    fn rejects_truncated_capture_record() {
        let line = &LINE[..LINE.len() - 1];
        let file = TestCapture::create(line, 1, line.len() as u64);
        assert!(
            file.scan()
                .unwrap_err()
                .to_string()
                .contains("unterminated")
        );
    }

    #[test]
    fn scans_archived_frame_over_two_mibibytes_within_default_writer_limit() {
        let mut line = serde_json::to_vec(&json!({
            "capture_sequence": 1,
            "received_monotonic_ns": 2,
            "source": "binance_spot",
            "kind": "bbo",
            "payload": {"b": "99", "a": "101"},
            "raw_text": " ".repeat(2 * 1024 * 1024),
        }))
        .unwrap();
        line.push(b'\n');
        assert!(line.len() > 2 * 1024 * 1024);
        let file = TestCapture::create(&line, 1, line.len() as u64);
        file.capture()
            .visit::<io::Error>(|_, event| {
                assert!(matches!(event.payload, Payload::Quote { price: 100.0 }));
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn oversized_line_reads_at_most_limit_plus_one() {
        let mut reader = Cursor::new(vec![b'x'; (MAX_LINE_BYTES * 2) as usize]);
        let mut buffer = Vec::new();
        assert_eq!(
            read_line(&mut reader, &mut buffer, MAX_LINE_BYTES + 1).unwrap() as u64,
            MAX_LINE_BYTES + 1
        );
        assert_eq!(reader.position(), MAX_LINE_BYTES + 1);
        let file = TestCapture::create(&buffer, 1, buffer.len() as u64);
        assert!(
            file.scan()
                .unwrap_err()
                .to_string()
                .contains("8 MiB line limit")
        );
    }

    #[test]
    fn missing_segment_is_a_read_failure() {
        let file = TestCapture::create(LINE, 1, LINE.len() as u64);
        let capture = file.capture();
        fs::remove_file(file.0.join(SEGMENT)).unwrap();
        let result = capture.visit::<io::Error>(|_, _| Ok(()));
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::NotFound);
    }
}
