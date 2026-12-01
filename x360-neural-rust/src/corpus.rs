use std::collections::{HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::model::{CONTEXT_SIZE, Random};

const VALIDATION_PERCENT: u64 = 10;
const OPEN_FILE_CACHE_CAPACITY: usize = 32;

#[derive(Clone, Copy)]
pub(crate) struct Example {
    pub(crate) context: [u8; CONTEXT_SIZE],
    pub(crate) target: u8,
}

struct FileRecord {
    path: PathBuf,
    length: u64,
}

#[derive(Clone, Copy)]
struct Span {
    file_index: usize,
    start: u64,
    end: u64,
}

struct CachedFile {
    file_index: usize,
    file: File,
}

pub(crate) struct Corpus {
    files: Vec<FileRecord>,
    open_files: VecDeque<CachedFile>,
    training_spans: Vec<Span>,
    validation_spans: Vec<Span>,
    training_bytes: u64,
    validation_bytes: u64,
    total_bytes: u64,
}

impl Corpus {
    pub(crate) fn load(paths: &[String]) -> Result<Self, String> {
        let mut discovered_paths = Vec::new();
        let mut seen_paths = HashSet::new();
        for path in paths {
            collect_files(Path::new(path), &mut discovered_paths, &mut seen_paths)?;
        }
        discovered_paths.sort();

        let mut corpus = Self {
            files: Vec::with_capacity(discovered_paths.len()),
            open_files: VecDeque::new(),
            training_spans: Vec::new(),
            validation_spans: Vec::new(),
            training_bytes: 0,
            validation_bytes: 0,
            total_bytes: 0,
        };

        for path in discovered_paths {
            let metadata = fs::metadata(&path)
                .map_err(|error| format!("cannot inspect input {}: {error}", path.display()))?;
            let length = metadata.len();
            if length == 0 {
                continue;
            }

            let file_index = corpus.files.len();
            let validation_len = if length > 1 {
                (length / VALIDATION_PERCENT).max(1)
            } else {
                0
            };
            let training_end = length - validation_len;
            corpus.training_spans.push(Span {
                file_index,
                start: 0,
                end: training_end,
            });
            corpus.training_bytes = corpus
                .training_bytes
                .checked_add(training_end)
                .ok_or_else(|| "training corpus size is too large".to_string())?;
            if validation_len > 0 {
                corpus.validation_spans.push(Span {
                    file_index,
                    start: training_end,
                    end: length,
                });
                corpus.validation_bytes = corpus
                    .validation_bytes
                    .checked_add(validation_len)
                    .ok_or_else(|| "validation corpus size is too large".to_string())?;
            }
            corpus.total_bytes = corpus
                .total_bytes
                .checked_add(length)
                .ok_or_else(|| "corpus size is too large".to_string())?;
            corpus.files.push(FileRecord { path, length });
        }

        if corpus.training_bytes == 0 {
            return Err("training inputs contain no non-empty files".to_string());
        }
        Ok(corpus)
    }

    pub(crate) fn file_count(&self) -> usize {
        self.files.len()
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub(crate) fn sample_training(&mut self, random: &mut Random) -> Result<Example, String> {
        let index = random.index(self.training_bytes);
        let (file_index, target_position) = Self::position_in(&self.training_spans, index)?;
        self.read_example(file_index, target_position)
    }

    pub(crate) fn training_examples(&mut self, limit: usize) -> Result<Vec<Example>, String> {
        let spans = self.training_spans.clone();
        self.select_examples(&spans, self.training_bytes, limit)
    }

    pub(crate) fn validation_examples(&mut self, limit: usize) -> Result<Vec<Example>, String> {
        let spans = self.validation_spans.clone();
        self.select_examples(&spans, self.validation_bytes, limit)
    }

    fn select_examples(
        &mut self,
        spans: &[Span],
        total_bytes: u64,
        limit: usize,
    ) -> Result<Vec<Example>, String> {
        let count = total_bytes.min(limit as u64) as usize;
        (0..count)
            .map(|sample_index| {
                let global_index = if count == 1 {
                    total_bytes / 2
                } else {
                    ((total_bytes - 1) as u128 * sample_index as u128 / (count - 1) as u128) as u64
                };
                self.example_at(spans, global_index)
            })
            .collect()
    }

    fn example_at(&mut self, spans: &[Span], index: u64) -> Result<Example, String> {
        let (file_index, target_position) = Self::position_in(spans, index)?;
        self.read_example(file_index, target_position)
    }

    fn position_in(spans: &[Span], mut index: u64) -> Result<(usize, u64), String> {
        let span = spans
            .iter()
            .find(|span| {
                let span_len = span.end - span.start;
                if index < span_len {
                    true
                } else {
                    index -= span_len;
                    false
                }
            })
            .ok_or_else(|| "sample index is outside the corpus".to_string())?;
        Ok((span.file_index, span.start + index))
    }

    fn read_example(&mut self, file_index: usize, target_position: u64) -> Result<Example, String> {
        let record = self
            .files
            .get(file_index)
            .ok_or_else(|| "sample refers to an unknown input file".to_string())?;
        if target_position >= record.length {
            return Err("sample position is outside its input file".to_string());
        }
        let path = record.path.clone();
        let context_start = target_position.saturating_sub(CONTEXT_SIZE as u64);
        let available = (target_position - context_start + 1) as usize;
        let read_start = CONTEXT_SIZE + 1 - available;

        let cached_position = self
            .open_files
            .iter()
            .position(|cached| cached.file_index == file_index);
        if let Some(position) = cached_position {
            let cached = self
                .open_files
                .remove(position)
                .ok_or_else(|| "input file cache is inconsistent".to_string())?;
            self.open_files.push_back(cached);
        } else {
            if self.open_files.len() == OPEN_FILE_CACHE_CAPACITY {
                self.open_files.pop_front();
            }
            let file = File::open(&path)
                .map_err(|error| format!("cannot open input {}: {error}", path.display()))?;
            self.open_files.push_back(CachedFile { file_index, file });
        }

        let cached = self
            .open_files
            .back_mut()
            .ok_or_else(|| "input file cache is empty".to_string())?;
        let mut bytes = [0; CONTEXT_SIZE + 1];
        cached
            .file
            .seek(SeekFrom::Start(context_start))
            .and_then(|_| cached.file.read_exact(&mut bytes[read_start..]))
            .map_err(|error| format!("cannot read input {}: {error}", path.display()))?;

        let context = bytes[..CONTEXT_SIZE]
            .try_into()
            .map_err(|_| "invalid sample context".to_string())?;
        Ok(Example {
            context,
            target: bytes[CONTEXT_SIZE],
        })
    }
}

fn collect_files(
    path: &Path,
    files: &mut Vec<PathBuf>,
    seen_paths: &mut HashSet<PathBuf>,
) -> Result<(), String> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|error| format!("cannot inspect input {}: {error}", path.display()))?;
    let file_type = metadata.file_type();
    if file_type.is_file() {
        let canonical_path = fs::canonicalize(path)
            .map_err(|error| format!("cannot resolve input {}: {error}", path.display()))?;
        if seen_paths.insert(canonical_path.clone()) {
            files.push(canonical_path);
        }
        return Ok(());
    }
    if !file_type.is_dir() {
        return Err(format!(
            "input {} is not a regular file or directory",
            path.display()
        ));
    }

    let mut entries = fs::read_dir(path)
        .map_err(|error| format!("cannot list input directory {}: {error}", path.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("cannot list input directory {}: {error}", path.display()))?;
    entries.sort_by_key(|entry| entry.file_name());

    for entry in entries {
        let entry_path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|error| format!("cannot inspect input {}: {error}", entry_path.display()))?;
        if file_type.is_file() || file_type.is_dir() {
            collect_files(&entry_path, files, seen_paths)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TEMP_ID: AtomicUsize = AtomicUsize::new(0);

    fn temporary_directory() -> PathBuf {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!(
            "x360-neural-corpus-test-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(path.join("nested")).unwrap();
        path
    }

    #[test]
    fn directory_inputs_keep_file_boundaries() {
        let directory = temporary_directory();
        fs::write(directory.join("first.bin"), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).unwrap();
        fs::write(directory.join("nested").join("second.bin"), [90, 91]).unwrap();
        let inputs = vec![directory.to_string_lossy().to_string()];
        let mut corpus = Corpus::load(&inputs).unwrap();
        let validation = corpus.validation_examples(10).unwrap();
        assert_eq!(validation.len(), 2);
        assert_eq!(validation[0].target, 10);
        assert_eq!(validation[1].target, 91);
        assert_eq!(validation[1].context[CONTEXT_SIZE - 1], 90);

        let training = corpus.training_examples(10).unwrap();
        let second_file_start = training
            .iter()
            .find(|example| example.target == 90)
            .unwrap();
        assert_eq!(second_file_start.context, [0; CONTEXT_SIZE]);

        drop(corpus);
        fs::remove_dir_all(directory).unwrap();
    }
}
