//! Bounded, hash-chained storage for hedge episode events on a dedicated worker.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};
use sha2::{Digest, Sha256};
use thiserror::Error;

const SCHEMA: u64 = 1;
const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Clone, Copy, Debug)]
struct Limits {
    file_bytes: u64,
    records: u64,
    row_bytes: usize,
}

const LIMITS: Limits = Limits {
    file_bytes: 256 * 1024 * 1024,
    records: 200_000,
    row_bytes: 256 * 1024,
};

#[derive(Debug, Error)]
pub(crate) enum JournalError {
    #[error("{0}")]
    Replay(&'static str),
    #[error("episode journal requires a private regular file with one link")]
    InsecureFile,
    #[error("episode journal requires Unix file permissions")]
    #[cfg(not(unix))]
    UnsupportedPlatform,
    #[error("episode journal requires a file path")]
    InvalidPath,
    #[error("episode journal is locked by another writer")]
    Locked,
    #[error("episode journal file changed while opening")]
    FileChanged,
    #[error("episode journal record {0} failed validation")]
    Corrupt(u64),
    #[error("episode journal file size limit exceeded")]
    FileLimit,
    #[error("episode journal record count limit exceeded")]
    RecordLimit,
    #[error("episode journal record size limit exceeded")]
    RowLimit,
    #[error("episode journal event could not be encoded")]
    Encoding,
    #[error("episode journal writer is poisoned after an append failure")]
    Poisoned,
    #[error("episode journal {operation} failed ({kind})")]
    Io {
        operation: &'static str,
        kind: io::ErrorKind,
    },
}

#[derive(Debug)]
pub(crate) struct Journal {
    file: File,
    limits: Limits,
    bytes: u64,
    sequence: u64,
    last_hash: String,
    poisoned: bool,
    rotation: Option<Rotation>,
    segment_start: u64,
}

#[derive(Debug)]
struct Rotation {
    base: PathBuf,
    index: u64,
    // Retain the first segment lock even after advancing to a new file.
    _lock: File,
}

fn segment_path(base: &Path, index: u64) -> PathBuf {
    let mut name = base.as_os_str().to_owned();
    name.push(format!(".part-{index:08}"));
    name.into()
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Envelope<'a> {
    schema: u64,
    sequence: u64,
    previous_hash: &'a str,
    hash: &'a str,
    #[serde(borrow)]
    payload: &'a RawValue,
}

impl Journal {
    /// Locks the journal, validates every complete record, and repairs a torn tail.
    pub(crate) fn open(path: &Path) -> Result<(Self, Vec<Value>), JournalError> {
        Self::open_with_limits(path, LIMITS)
    }

    fn open_with_limits(path: &Path, limits: Limits) -> Result<(Self, Vec<Value>), JournalError> {
        let mut records = Vec::new();
        let journal = Self::load(path, limits, false, |_, _, payload| {
            records.push(payload);
            Ok(())
        })?;
        Ok((journal, records))
    }

    pub(crate) fn open_rotating(
        path: &Path,
        visit: impl FnMut(u64, &str, Value) -> Result<(), &'static str>,
    ) -> Result<Self, JournalError> {
        Self::load(path, LIMITS, true, visit)
    }

    pub(crate) fn tip(&self) -> (u64, &str) {
        (self.sequence, &self.last_hash)
    }

    fn load(
        path: &Path,
        limits: Limits,
        rotate: bool,
        mut visit: impl FnMut(u64, &str, Value) -> Result<(), &'static str>,
    ) -> Result<Self, JournalError> {
        let file = open_private_file(path)?;
        let mut journal = Self {
            file,
            limits,
            bytes: 0,
            sequence: 0,
            last_hash: GENESIS_HASH.into(),
            poisoned: false,
            rotation: None,
            segment_start: 0,
        };
        let mut end = 0;
        if rotate {
            let mut prefix = path
                .file_name()
                .ok_or(JournalError::InvalidPath)?
                .to_os_string();
            prefix.push(".part-");
            let directory = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let mut count = 0;
            for entry in std::fs::read_dir(directory).map_err(|e| io_error("list", e))? {
                let entry = entry.map_err(|e| io_error("list", e))?;
                let name = entry.file_name();
                let Some(suffix) = name
                    .as_encoded_bytes()
                    .strip_prefix(prefix.as_encoded_bytes())
                else {
                    continue;
                };
                let index = std::str::from_utf8(suffix)
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .ok_or(JournalError::InvalidPath)?;
                if segment_path(path, index).file_name() != Some(&name) || index == 0 {
                    return Err(JournalError::InvalidPath);
                }
                end = end.max(index);
                count += 1;
            }
            if count != end {
                return Err(JournalError::FileChanged);
            }
            journal.rotation = Some(Rotation {
                base: path.to_owned(),
                index: 0,
                _lock: journal.file.try_clone().map_err(|e| io_error("lock", e))?,
            });
        }
        for index in 0..=end {
            if index > 0 {
                journal.advance(false)?;
            }
            journal.read_segment(index == end, &mut visit)?;
        }
        Ok(journal)
    }

    fn advance(&mut self, create: bool) -> Result<(), JournalError> {
        let rotation = self.rotation.as_mut().ok_or(JournalError::FileLimit)?;
        let next = rotation.index + 1;
        let path = segment_path(&rotation.base, next);
        if path.try_exists().map_err(|e| io_error("stat", e))? == create {
            return Err(JournalError::FileChanged);
        }
        let file = open_private_file(&path)?;
        if create && file.metadata().map_err(|e| io_error("stat", e))?.len() != 0 {
            return Err(JournalError::FileChanged);
        }
        self.file = file;
        self.bytes = 0;
        self.segment_start = self.sequence;
        rotation.index = next;
        Ok(())
    }

    fn read_segment(
        &mut self,
        tail: bool,
        visit: &mut impl FnMut(u64, &str, Value) -> Result<(), &'static str>,
    ) -> Result<(), JournalError> {
        let limits = self.limits;
        let file_size = self.file.metadata().map_err(|e| io_error("stat", e))?.len();
        if file_size > limits.file_bytes {
            return Err(JournalError::FileLimit);
        }
        let mut reader = BufReader::new(&self.file);
        let mut row = Vec::new();
        let mut read_bytes = 0;

        loop {
            row.clear();
            let row_cap = (limits.row_bytes as u64).min(limits.file_bytes - self.bytes);
            let size = (&mut reader)
                .take(row_cap + 1)
                .read_until(b'\n', &mut row)
                .map_err(|err| io_error("read", err))?;
            if size == 0 {
                break;
            }
            read_bytes = self.bytes + size as u64;
            if read_bytes > limits.file_bytes {
                return Err(JournalError::FileLimit);
            }
            if size > limits.row_bytes {
                return Err(JournalError::RowLimit);
            }
            if row.last() != Some(&b'\n') {
                break;
            }
            if self.sequence - self.segment_start == limits.records {
                return Err(JournalError::RecordLimit);
            }

            let sequence = self.sequence + 1;
            let invalid = |_| JournalError::Corrupt(sequence);
            let entry: Envelope<'_> = serde_json::from_slice(&row).map_err(invalid)?;
            let payload: Value = serde_json::from_str(entry.payload.get()).map_err(invalid)?;
            let canonical = serde_json::to_vec(&payload).map_err(invalid)?;
            let hash = record_hash(sequence, &self.last_hash, &canonical);
            if entry.schema != SCHEMA
                || entry.sequence != sequence
                || entry.previous_hash != self.last_hash
                || entry.hash != hash
                || canonical != entry.payload.get().as_bytes()
            {
                return Err(JournalError::Corrupt(sequence));
            }
            visit(sequence, &hash, payload).map_err(JournalError::Replay)?;
            self.bytes = read_bytes;
            self.sequence = sequence;
            self.last_hash = hash;
        }

        if read_bytes != file_size {
            return Err(JournalError::FileChanged);
        }
        if !tail && (self.bytes == 0 || read_bytes != self.bytes) {
            return Err(JournalError::FileChanged);
        }
        if read_bytes != self.bytes {
            self.file
                .set_len(self.bytes)
                .and_then(|()| self.file.sync_data())
                .map_err(|err| io_error("repair", err))?;
        }
        Ok(())
    }

    /// Appends a record and synchronizes its bytes before reporting success.
    pub(crate) fn append(&mut self, payload: &Value) -> Result<(), JournalError> {
        if self.poisoned {
            return Err(JournalError::Poisoned);
        }
        // A caller cannot skip a failed event and continue publishing the episode.
        self.poisoned = true;
        let full = self.sequence - self.segment_start == self.limits.records;
        if full && self.rotation.is_none() {
            return Err(JournalError::RecordLimit);
        }

        let mut encoded = BoundedBytes::new(self.limits.row_bytes);
        serde_json::to_writer(&mut encoded, payload).map_err(encoding_error)?;
        let decoded: Value = serde_json::from_slice(&encoded.bytes).map_err(encoding_error)?;
        if &decoded != payload {
            return Err(JournalError::Encoding);
        }
        let sequence = self.sequence + 1;
        let hash = record_hash(sequence, &self.last_hash, &encoded.bytes);
        let entry = Envelope {
            schema: SCHEMA,
            sequence,
            previous_hash: &self.last_hash,
            hash: &hash,
            payload: serde_json::from_slice(&encoded.bytes).map_err(encoding_error)?,
        };
        let mut row = BoundedBytes::new(self.limits.row_bytes - 1);
        serde_json::to_writer(&mut row, &entry).map_err(encoding_error)?;
        row.bytes.push(b'\n');
        let size = row.bytes.len() as u64;
        if self.rotation.is_some()
            && size <= self.limits.file_bytes
            && (full || self.bytes + size > self.limits.file_bytes)
        {
            self.advance(true)?;
        }
        let total_bytes = self.bytes + size;
        if total_bytes > self.limits.file_bytes {
            return Err(JournalError::FileLimit);
        }

        self.file
            .write_all(&row.bytes)
            .and_then(|()| self.file.sync_data())
            .map_err(|err| io_error("append", err))?;
        self.bytes = total_bytes;
        self.sequence = sequence;
        self.last_hash = hash;
        self.poisoned = false;
        Ok(())
    }
}

fn record_hash(sequence: u64, previous_hash: &str, canonical_payload: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"episode-journal-v1\0");
    hasher.update(sequence.to_be_bytes());
    hasher.update(previous_hash);
    hasher.update(canonical_payload);
    format!("{:x}", hasher.finalize())
}

struct BoundedBytes {
    bytes: Vec<u8>,
    max: usize,
}

impl BoundedBytes {
    fn new(max: usize) -> Self {
        Self {
            bytes: Vec::new(),
            max,
        }
    }
}

impl Write for BoundedBytes {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.max - self.bytes.len() {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn encoding_error(error: serde_json::Error) -> JournalError {
    if error.io_error_kind() == Some(io::ErrorKind::FileTooLarge) {
        JournalError::RowLimit
    } else {
        JournalError::Encoding
    }
}

fn io_error(operation: &'static str, error: io::Error) -> JournalError {
    JournalError::Io {
        operation,
        kind: error.kind(),
    }
}

#[cfg(unix)]
pub(crate) fn open_private_file(path: &Path) -> Result<File, JournalError> {
    use std::fs::{self, Metadata, OpenOptions, TryLockError};
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

    fn check_file(metadata: &Metadata) -> Result<(), JournalError> {
        if !metadata.is_file() || metadata.nlink() != 1 || metadata.mode() & 0o7777 != 0o600 {
            return Err(JournalError::InsecureFile);
        }
        Ok(())
    }

    fn same_file(a: &Metadata, b: &Metadata) -> bool {
        a.dev() == b.dev() && a.ino() == b.ino()
    }

    if path.file_name().is_none() {
        return Err(JournalError::InvalidPath);
    }
    let directory = parent_directory(path);
    ensure_directory(directory).map_err(|err| io_error("create directory", err))?;

    let (file, existing) = match OpenOptions::new()
        .read(true)
        .append(true)
        .mode(0o600)
        .create_new(true)
        .open(path)
    {
        Ok(file) => (file, None),
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            let metadata = fs::symlink_metadata(path).map_err(|err| io_error("stat", err))?;
            check_file(&metadata)?;
            let file = OpenOptions::new()
                .read(true)
                .append(true)
                .open(path)
                .map_err(|err| io_error("open", err))?;
            (file, Some(metadata))
        }
        Err(err) => return Err(io_error("create", err)),
    };
    file.try_lock().map_err(|err| match err {
        TryLockError::WouldBlock => JournalError::Locked,
        TryLockError::Error(err) => io_error("lock", err),
    })?;
    if existing.is_none() {
        file.set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|err| io_error("set permissions", err))?;
    }

    let handle = file.metadata().map_err(|err| io_error("stat", err))?;
    let named = fs::symlink_metadata(path).map_err(|err| io_error("stat", err))?;
    check_file(&handle)?;
    check_file(&named)?;
    if !same_file(&handle, &named) || existing.is_some_and(|prior| !same_file(&handle, &prior)) {
        return Err(JournalError::FileChanged);
    }

    // Also sync the directory when another process won the create race.
    file.sync_all()
        .and_then(|()| sync_directory(directory))
        .map_err(|err| io_error("sync file and directory", err))?;
    Ok(file)
}

#[cfg(not(unix))]
pub(crate) fn open_private_file(_path: &Path) -> Result<File, JournalError> {
    Err(JournalError::UnsupportedPlatform)
}

#[cfg(unix)]
fn parent_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

#[cfg(unix)]
fn ensure_directory(path: &Path) -> io::Result<()> {
    use std::fs::{self, DirBuilder};
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};

    match fs::metadata(path) {
        Ok(metadata) if metadata.is_dir() => return Ok(()),
        Ok(_) => return Err(io::ErrorKind::NotADirectory.into()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => (),
        Err(err) => return Err(err),
    }
    let parent = parent_directory(path);
    ensure_directory(parent)?;
    match DirBuilder::new().mode(0o700).create(path) {
        Ok(()) => fs::set_permissions(path, fs::Permissions::from_mode(0o700))?,
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists && fs::metadata(path)?.is_dir() => {}
        Err(err) => return Err(err),
    }
    sync_directory(path)?;
    sync_directory(parent)
}

#[cfg(unix)]
fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs::{self, OpenOptions};
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDirectory(PathBuf);

    impl TempDirectory {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let directory = std::env::temp_dir().join(format!(
                "episode-journal-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&directory).unwrap();
            Self(directory)
        }

        fn journal_path(&self) -> PathBuf {
            self.0.join("private").join("journal.ndjson")
        }
    }

    impl Drop for TempDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn rotation_keeps_the_lock_chain_and_order_across_record_and_byte_limits() {
        for limits in [
            Limits {
                records: 2,
                ..LIMITS
            },
            Limits {
                file_bytes: 430,
                ..LIMITS
            },
        ] {
            let tmp = TempDirectory::new();
            let path = tmp.journal_path();
            let mut writer = Journal::load(&path, limits, true, |_, _, _| Ok(())).unwrap();
            for n in 1..=5 {
                writer.append(&json!(n)).unwrap();
            }
            assert!(segment_path(&path, 2).exists());
            assert!(matches!(
                Journal::open_rotating(&path, |_, _, _| Ok(())),
                Err(JournalError::Locked)
            ));
            let tip = writer.last_hash.clone();
            drop(writer);
            let mut rows = vec![];
            let mut writer = Journal::load(&path, limits, true, |seq, _, v| {
                rows.push((seq, v));
                Ok(())
            })
            .unwrap();
            assert_eq!(rows, (1..=5).map(|n| (n, json!(n))).collect::<Vec<_>>());
            assert_eq!(writer.tip(), (5, tip.as_str()));
            writer.append(&json!(6)).unwrap();
            drop(writer);
            fs::remove_file(segment_path(&path, 1)).unwrap();
            assert!(Journal::open_rotating(&path, |_, _, _| Ok(())).is_err());
        }
    }

    #[test]
    fn torn_sealed_segments_are_never_repaired() {
        let tmp = TempDirectory::new();
        let path = tmp.journal_path();
        let mut writer = Journal::load(
            &path,
            Limits {
                records: 1,
                ..LIMITS
            },
            true,
            |_, _, _| Ok(()),
        )
        .unwrap();
        writer.append(&json!(1)).unwrap();
        writer.append(&json!(2)).unwrap();
        drop(writer);
        let len = fs::metadata(&path).unwrap().len() - 1;
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(len)
            .unwrap();
        assert!(Journal::open_rotating(&path, |_, _, _| Ok(())).is_err());
        assert_eq!(fs::metadata(path).unwrap().len(), len);
    }

    #[test]
    fn append_reopens_and_replays_in_order() {
        let directory = TempDirectory::new();
        let path = directory.journal_path();
        let first = json!({"account": "example", "nested": {"z": -0.12, "a": [1, "2"]}});
        let second = json!({"close": true});
        let (mut journal, empty) = Journal::open(&path).unwrap();
        assert!(empty.is_empty());
        journal.append(&first).unwrap();
        drop(journal);

        let (mut journal, replayed) = Journal::open(&path).unwrap();
        assert_eq!(replayed, std::slice::from_ref(&first));
        journal.append(&second).unwrap();
        drop(journal);

        let (_, replayed) = Journal::open(&path).unwrap();
        assert_eq!(replayed, [first, second]);
    }

    #[test]
    fn changed_payload_fails_validation_without_discarding_rows() {
        let directory = TempDirectory::new();
        let path = directory.journal_path();
        let (mut journal, _) = Journal::open(&path).unwrap();
        journal.append(&json!({"event": "one"})).unwrap();
        journal.append(&json!({"event": "two"})).unwrap();
        drop(journal);
        let tampered = fs::read_to_string(&path).unwrap().replace("two", "bad");
        fs::write(&path, &tampered).unwrap();

        assert!(matches!(
            Journal::open(&path),
            Err(JournalError::Corrupt(2))
        ));
        assert_eq!(fs::read_to_string(&path).unwrap(), tampered);
    }

    #[test]
    fn malformed_complete_final_record_is_not_repaired() {
        let directory = TempDirectory::new();
        let path = directory.journal_path();
        let (journal, _) = Journal::open(&path).unwrap();
        drop(journal);
        let invalid = b"{\"schema\":\n";
        fs::write(&path, invalid).unwrap();

        assert!(matches!(
            Journal::open(&path),
            Err(JournalError::Corrupt(1))
        ));
        assert_eq!(fs::read(&path).unwrap(), invalid);
    }

    #[test]
    fn torn_tail_is_truncated_before_appending() {
        let directory = TempDirectory::new();
        let path = directory.journal_path();
        let (mut journal, _) = Journal::open(&path).unwrap();
        journal.append(&json!("one")).unwrap();
        let durable_length = journal.bytes;
        drop(journal);
        OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"{\"schema\":1,")
            .unwrap();

        let (mut journal, replayed) = Journal::open(&path).unwrap();
        assert_eq!(replayed, [json!("one")]);
        assert_eq!(fs::metadata(&path).unwrap().len(), durable_length);
        journal.append(&json!("two")).unwrap();
        drop(journal);
        assert_eq!(
            Journal::open(&path).unwrap().1,
            [json!("one"), json!("two")]
        );
    }

    #[test]
    fn separate_open_cannot_lock_an_active_journal() {
        let directory = TempDirectory::new();
        let path = directory.journal_path();
        let (journal, _) = Journal::open(&path).unwrap();

        assert!(matches!(Journal::open(&path), Err(JournalError::Locked)));
        drop(journal);
        assert!(Journal::open(&path).is_ok());
    }

    #[test]
    fn new_files_and_directories_have_private_modes() {
        let directory = TempDirectory::new();
        let path = directory.journal_path();
        let (_journal, _) = Journal::open(&path).unwrap();

        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o7777,
            0o600
        );
        assert_eq!(
            fs::metadata(path.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o7777,
            0o700
        );
    }

    #[test]
    fn insecure_file_symlink_hardlink_and_directory_are_rejected() {
        let directory = TempDirectory::new();
        let path = directory.journal_path();
        let (journal, _) = Journal::open(&path).unwrap();
        drop(journal);

        let link = directory.0.join("symlink.ndjson");
        symlink(&path, &link).unwrap();
        assert!(matches!(
            Journal::open(&link),
            Err(JournalError::InsecureFile)
        ));
        assert!(matches!(
            Journal::open(&directory.0),
            Err(JournalError::InsecureFile)
        ));

        let hardlink = directory.0.join("hardlink.ndjson");
        fs::hard_link(&path, &hardlink).unwrap();
        assert!(matches!(
            Journal::open(&path),
            Err(JournalError::InsecureFile)
        ));
        fs::remove_file(hardlink).unwrap();

        fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
        assert!(matches!(
            Journal::open(&path),
            Err(JournalError::InsecureFile)
        ));
    }

    #[test]
    fn append_and_replay_enforce_file_record_and_row_limits() {
        let directory = TempDirectory::new();
        let path = directory.journal_path();
        let (mut journal, _) = Journal::open(&path).unwrap();
        journal.append(&Value::Null).unwrap();
        let bytes = journal.bytes;
        drop(journal);

        for (limits, expected) in [
            (
                Limits {
                    file_bytes: bytes,
                    ..LIMITS
                },
                JournalError::FileLimit,
            ),
            (
                Limits {
                    records: 1,
                    ..LIMITS
                },
                JournalError::RecordLimit,
            ),
            (
                Limits {
                    row_bytes: bytes as usize,
                    ..LIMITS
                },
                JournalError::RowLimit,
            ),
        ] {
            let (mut journal, _) = Journal::open_with_limits(&path, limits).unwrap();
            let error = journal.append(&json!("a longer record")).unwrap_err();
            assert_eq!(error.to_string(), expected.to_string());
            assert!(matches!(
                journal.append(&Value::Null),
                Err(JournalError::Poisoned)
            ));
        }

        let too_small = Limits {
            file_bytes: bytes - 1,
            ..LIMITS
        };
        assert!(matches!(
            Journal::open_with_limits(&path, too_small),
            Err(JournalError::FileLimit)
        ));
        let too_small = Limits {
            records: 0,
            ..LIMITS
        };
        assert!(matches!(
            Journal::open_with_limits(&path, too_small),
            Err(JournalError::RecordLimit)
        ));
        let too_small = Limits {
            row_bytes: bytes as usize - 1,
            ..LIMITS
        };
        assert!(matches!(
            Journal::open_with_limits(&path, too_small),
            Err(JournalError::RowLimit)
        ));
    }

    #[test]
    fn failed_write_poisons_writer_and_preserves_prior_records() {
        let directory = TempDirectory::new();
        let path = directory.journal_path();
        let (mut journal, _) = Journal::open(&path).unwrap();
        journal.append(&json!("durable")).unwrap();
        journal.file = File::open(&path).unwrap();

        assert!(matches!(
            journal.append(&json!("failed")),
            Err(JournalError::Io {
                operation: "append",
                ..
            })
        ));
        assert!(matches!(
            journal.append(&json!("later")),
            Err(JournalError::Poisoned)
        ));
        drop(journal);
        assert_eq!(Journal::open(&path).unwrap().1, [json!("durable")]);
    }
}
