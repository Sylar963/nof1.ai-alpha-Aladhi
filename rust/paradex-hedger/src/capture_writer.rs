//! Durable, bounded capture journal for a dedicated public-feed writer worker.

use serde_json::{Map, Value, json};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const MAX_ROW: usize = 8 * 1024 * 1024;
const MAX_SEGMENT: u64 = 128 * 1024 * 1024;
const MAX_CAPTURE: u64 = 1024 * 1024 * 1024;

pub(crate) struct CaptureJournal {
    directory: PathBuf,
    segment: Option<File>,
    segment_number: u64,
    segment_bytes: u64,
    durable_records: u64,
    durable_bytes: u64,
    closed: bool,
    failed: bool,
}

impl CaptureJournal {
    pub(crate) fn create(directory: &Path, manifest: &Map<String, Value>) -> io::Result<Self> {
        if manifest
            .get("capture_schema_version")
            .and_then(Value::as_u64)
            != Some(1)
        {
            return Err(invalid("manifest requires capture_schema_version=1"));
        }
        let manifest_bytes = serde_json::to_vec(manifest).map_err(invalid)?;
        if manifest_bytes.len() > 2 * 1024 * 1024 {
            return Err(invalid("manifest exceeds 2 MiB"));
        }
        fs::create_dir(directory)?;
        let directory = directory.canonicalize()?;
        let journal = Self {
            directory,
            segment: None,
            segment_number: 0,
            segment_bytes: 0,
            durable_records: 0,
            durable_bytes: 0,
            closed: false,
            failed: false,
        };
        let mut manifest_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(journal.directory.join("manifest.json"))?;
        manifest_file.write_all(&manifest_bytes)?;
        manifest_file.sync_all()?;
        journal.status()?;
        let parent = journal
            .directory
            .parent()
            .ok_or_else(|| invalid("capture directory has no parent"))?;
        sync_directory(parent)?;
        Ok(journal)
    }

    /// A dedicated worker publishes one durable prefix for a bounded receipt-order batch.
    pub(crate) fn append_batch(&mut self, records: &[Map<String, Value>]) -> io::Result<()> {
        if self.closed || self.failed {
            return Err(invalid("capture journal is closed or failed"));
        }
        if records.is_empty() {
            return Ok(());
        }
        let result = (|| {
            let mut written_records = self.durable_records;
            let mut written_bytes = self.durable_bytes;
            for record in records {
                written_records = written_records
                    .checked_add(1)
                    .ok_or_else(|| invalid("sequence overflow"))?;
                written_bytes = self.write_record(record, written_records, written_bytes)?;
            }
            self.segment
                .as_ref()
                .ok_or_else(|| invalid("missing segment"))?
                .sync_data()?;
            self.durable_records = written_records;
            self.durable_bytes = written_bytes;
            self.status()
        })();
        if result.is_err() {
            let _ = self.mark_failed();
        }
        result
    }

    fn write_record(
        &mut self,
        record: &Map<String, Value>,
        sequence: u64,
        written_bytes: u64,
    ) -> io::Result<u64> {
        if record.contains_key("capture_sequence") {
            return Err(invalid("record already has capture_sequence"));
        }
        let mut row = record.clone();
        row.insert("capture_sequence".into(), json!(sequence));
        let mut bytes = serde_json::to_vec(&row).map_err(invalid)?;
        bytes.push(b'\n');
        let size = u64::try_from(bytes.len()).map_err(invalid)?;
        if bytes.len() > MAX_ROW {
            return Err(invalid("capture record exceeds 8 MiB"));
        }
        let next_total = written_bytes
            .checked_add(size)
            .ok_or_else(|| invalid("capture byte overflow"))?;
        if next_total > MAX_CAPTURE {
            return Err(invalid("capture total byte limit exceeded"));
        }
        if self.segment.is_none() || self.segment_bytes + size > MAX_SEGMENT {
            self.rotate()?;
        }
        let segment = self
            .segment
            .as_mut()
            .ok_or_else(|| invalid("missing segment"))?;
        segment.write_all(&bytes)?;
        self.segment_bytes += size;
        Ok(next_total)
    }

    fn rotate(&mut self) -> io::Result<()> {
        if let Some(segment) = self.segment.as_ref() {
            segment.sync_data()?;
        }
        self.segment.take();
        self.segment_number = self
            .segment_number
            .checked_add(1)
            .ok_or_else(|| invalid("segment overflow"))?;
        let name = format!("records-{:020}.ndjson", self.segment_number);
        self.segment = Some(
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(self.directory.join(name))?,
        );
        self.segment_bytes = 0;
        sync_directory(&self.directory)
    }

    pub(crate) fn close(mut self) -> io::Result<()> {
        if self.failed || self.durable_records == 0 {
            return Err(invalid("failed or empty capture cannot close healthy"));
        }
        self.segment.take();
        self.closed = true;
        let result = self.status();
        if result.is_err() {
            let _ = self.mark_failed();
        }
        result
    }

    pub(crate) fn fail(mut self) -> io::Result<()> {
        self.mark_failed()
    }

    fn mark_failed(&mut self) -> io::Result<()> {
        self.segment.take();
        self.closed = false;
        self.failed = true;
        self.status()
    }

    fn status(&self) -> io::Result<()> {
        let status = json!({
            "durable_records": self.durable_records,
            "durable_bytes": self.durable_bytes,
            "closed": self.closed,
            "failed": self.failed,
        });
        let path = self.directory.join("status.json");
        let staging = self.directory.join("status.json.tmp");
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&staging)?;
        serde_json::to_writer(&mut file, &status)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        fs::rename(staging, path)?;
        sync_directory(&self.directory)
    }
}

impl Drop for CaptureJournal {
    fn drop(&mut self) {
        if !self.closed && !self.failed {
            let _ = self.mark_failed();
        }
    }
}

fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}

fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::Capture;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn temporary() -> PathBuf {
        std::env::temp_dir().join(format!(
            "rust-capture-journal-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[test]
    fn closed_capture_replays_with_contiguous_durable_prefix() {
        let path = temporary();
        let manifest = json!({"capture_schema_version":1})
            .as_object()
            .unwrap()
            .clone();
        let mut journal = CaptureJournal::create(&path, &manifest).unwrap();
        let rows = [
            json!({"received_monotonic_ns":1,"source":"binance_spot","kind":"control"})
                .as_object()
                .unwrap()
                .clone(),
            json!({"received_monotonic_ns":2,"source":"paradex","kind":"control"})
                .as_object()
                .unwrap()
                .clone(),
        ];
        journal.append_batch(&rows).unwrap();
        journal.close().unwrap();
        let capture = Capture::open(&path).unwrap();
        let mut seen = Vec::new();
        capture
            .visit::<io::Error>(|sequence, _| {
                seen.push(sequence);
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, [1, 2]);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn rejected_record_marks_capture_failed_and_unreplayable() {
        let path = temporary();
        let manifest = json!({"capture_schema_version":1})
            .as_object()
            .unwrap()
            .clone();
        let mut journal = CaptureJournal::create(&path, &manifest).unwrap();
        let row = json!({"capture_sequence":999}).as_object().unwrap().clone();
        assert!(journal.append_batch(&[row]).is_err());
        assert!(journal.append_batch(&[Map::new()]).is_err());
        assert!(Capture::open(&path).is_err());
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn failed_batch_status_keeps_the_last_synced_totals() {
        let path = temporary();
        let manifest = json!({"capture_schema_version":1});
        let mut journal = CaptureJournal::create(&path, manifest.as_object().unwrap()).unwrap();
        let row = json!({"received_monotonic_ns":1});
        let row = row.as_object().unwrap();
        journal.append_batch(std::slice::from_ref(row)).unwrap();
        let status_path = path.join("status.json");
        let mut expected: Value = serde_json::from_slice(&fs::read(&status_path).unwrap()).unwrap();
        expected["failed"] = json!(true);

        let rejected = json!({"capture_sequence":999});
        let batch = [row.clone(), rejected.as_object().unwrap().clone()];
        assert!(journal.append_batch(&batch).is_err());

        let status: Value = serde_json::from_slice(&fs::read(status_path).unwrap()).unwrap();
        assert_eq!(status, expected);
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn dropping_an_open_journal_marks_it_failed() {
        let path = temporary();
        let manifest = json!({"capture_schema_version":1});
        let journal = CaptureJournal::create(&path, manifest.as_object().unwrap()).unwrap();
        drop(journal);

        let status: Value =
            serde_json::from_slice(&fs::read(path.join("status.json")).unwrap()).unwrap();
        assert_eq!(status["failed"], true);
        fs::remove_dir_all(path).unwrap();
    }
}
