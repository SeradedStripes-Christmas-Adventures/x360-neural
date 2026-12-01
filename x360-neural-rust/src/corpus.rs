use std::fs;

use crate::model::{CONTEXT_SIZE, Random};

const VALIDATION_PERCENT: usize = 10;

#[derive(Clone, Copy)]
pub(crate) struct Example {
    pub(crate) context: [u8; CONTEXT_SIZE],
    pub(crate) target: u8,
}

struct Span {
    file_index: usize,
    start: usize,
    end: usize,
}

pub(crate) struct Corpus {
    files: Vec<Vec<u8>>,
    training_spans: Vec<Span>,
    validation_spans: Vec<Span>,
    training_bytes: usize,
    validation_bytes: usize,
    total_bytes: usize,
}

impl Corpus {
    pub(crate) fn load(paths: &[String]) -> Result<Self, String> {
        let mut files = Vec::with_capacity(paths.len());
        for path in paths {
            let bytes = fs::read(path)
                .map_err(|error| format!("cannot read input file {path}: {error}"))?;
            files.push(bytes);
        }
        Self::from_files(files)
    }

    pub(crate) fn from_files(files: Vec<Vec<u8>>) -> Result<Self, String> {
        let mut corpus = Self {
            files: Vec::new(),
            training_spans: Vec::new(),
            validation_spans: Vec::new(),
            training_bytes: 0,
            validation_bytes: 0,
            total_bytes: 0,
        };

        for bytes in files.into_iter().filter(|bytes| !bytes.is_empty()) {
            let file_index = corpus.files.len();
            let file_len = bytes.len();
            let validation_len = if file_len > 1 {
                (file_len / VALIDATION_PERCENT).max(1)
            } else {
                0
            };
            let training_end = file_len - validation_len;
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
                    end: file_len,
                });
                corpus.validation_bytes = corpus
                    .validation_bytes
                    .checked_add(validation_len)
                    .ok_or_else(|| "validation corpus size is too large".to_string())?;
            }
            corpus.total_bytes = corpus
                .total_bytes
                .checked_add(file_len)
                .ok_or_else(|| "corpus size is too large".to_string())?;
            corpus.files.push(bytes);
        }

        if corpus.training_bytes == 0 {
            return Err("training files are empty".to_string());
        }
        Ok(corpus)
    }

    pub(crate) fn file_count(&self) -> usize {
        self.files.len()
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub(crate) fn sample_training(&self, random: &mut Random) -> Example {
        let index = random.index(self.training_bytes);
        self.example_at(&self.training_spans, index)
    }

    pub(crate) fn training_examples(&self, limit: usize) -> Vec<Example> {
        Self::select_examples(
            &self.files,
            &self.training_spans,
            self.training_bytes,
            limit,
        )
    }

    pub(crate) fn validation_examples(&self, limit: usize) -> Vec<Example> {
        Self::select_examples(
            &self.files,
            &self.validation_spans,
            self.validation_bytes,
            limit,
        )
    }

    fn select_examples(
        files: &[Vec<u8>],
        spans: &[Span],
        total_bytes: usize,
        limit: usize,
    ) -> Vec<Example> {
        let count = total_bytes.min(limit);
        (0..count)
            .map(|sample_index| {
                let global_index = if count == 1 {
                    total_bytes / 2
                } else {
                    ((total_bytes - 1) as u128 * sample_index as u128 / (count - 1) as u128)
                        as usize
                };
                Self::example_at_in(files, spans, global_index)
            })
            .collect()
    }

    fn example_at(&self, spans: &[Span], index: usize) -> Example {
        Self::example_at_in(&self.files, spans, index)
    }

    fn example_at_in(files: &[Vec<u8>], spans: &[Span], mut index: usize) -> Example {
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
            .expect("index is within the corpus span length");
        let target_position = span.start + index;
        let file = &files[span.file_index];
        let mut context = [0; CONTEXT_SIZE];
        for (position, value) in context.iter_mut().enumerate() {
            let distance = CONTEXT_SIZE - position;
            if target_position >= distance {
                *value = file[target_position - distance];
            }
        }
        Example {
            context,
            target: file[target_position],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_data_keeps_file_boundaries() {
        let corpus =
            Corpus::from_files(vec![vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10], vec![90, 91]]).unwrap();
        let validation = corpus.validation_examples(10);
        assert_eq!(validation.len(), 2);
        assert_eq!(validation[0].target, 10);
        assert_eq!(validation[1].target, 91);
        assert_eq!(validation[1].context[CONTEXT_SIZE - 1], 90);

        let training = corpus.training_examples(10);
        let second_file_start = training
            .iter()
            .find(|example| example.target == 90)
            .unwrap();
        assert_eq!(second_file_start.context, [0; CONTEXT_SIZE]);
    }
}
