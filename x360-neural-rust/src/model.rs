use std::fs;
use std::io;

pub(crate) const VOCAB_SIZE: usize = 256;
pub(crate) const CONTEXT_SIZE: usize = 8;
const EMBEDDING_SIZE: usize = 16;
const HIDDEN_SIZE: usize = 64;
const MAGIC: &[u8; 8] = b"X360NLM1";

const EMBEDDING_START: usize = 0;
const W1_START: usize = VOCAB_SIZE * EMBEDDING_SIZE;
const B1_START: usize = W1_START + CONTEXT_SIZE * EMBEDDING_SIZE * HIDDEN_SIZE;
const W2_START: usize = B1_START + HIDDEN_SIZE;
const B2_START: usize = W2_START + HIDDEN_SIZE * VOCAB_SIZE;
const PARAMETER_COUNT: usize = B2_START + VOCAB_SIZE;

pub(crate) struct Model {
    parameters: Vec<f32>,
}

pub(crate) struct Random(u64);

impl Random {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(crate) fn index(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1_u32 << 24) as f32
    }
}

impl Model {
    pub(crate) fn new(seed: u64) -> Self {
        let mut random = Random::new(seed);
        let mut parameters = vec![0.0; PARAMETER_COUNT];
        let embedding_scale = (1.0 / EMBEDDING_SIZE as f32).sqrt();
        for value in &mut parameters[EMBEDDING_START..W1_START] {
            *value = (random.unit() * 2.0 - 1.0) * embedding_scale;
        }

        let w1_scale = (2.0 / (CONTEXT_SIZE * EMBEDDING_SIZE + HIDDEN_SIZE) as f32).sqrt();
        for value in &mut parameters[W1_START..B1_START] {
            *value = (random.unit() * 2.0 - 1.0) * w1_scale;
        }

        let w2_scale = (2.0 / (HIDDEN_SIZE + VOCAB_SIZE) as f32).sqrt();
        for value in &mut parameters[W2_START..B2_START] {
            *value = (random.unit() * 2.0 - 1.0) * w2_scale;
        }

        Self { parameters }
    }

    pub(crate) fn probabilities(&self, context: &[u8; CONTEXT_SIZE]) -> [f32; VOCAB_SIZE] {
        self.forward(context).1
    }

    fn forward(&self, context: &[u8; CONTEXT_SIZE]) -> ([f32; HIDDEN_SIZE], [f32; VOCAB_SIZE]) {
        let mut hidden = [0.0; HIDDEN_SIZE];
        for (position, byte) in context.iter().enumerate() {
            let embedding_start = EMBEDDING_START + *byte as usize * EMBEDDING_SIZE;
            for dimension in 0..EMBEDDING_SIZE {
                let input = self.parameters[embedding_start + dimension];
                let input_index = position * EMBEDDING_SIZE + dimension;
                let weight_start = W1_START + input_index * HIDDEN_SIZE;
                for (unit, value) in hidden.iter_mut().enumerate() {
                    *value += input * self.parameters[weight_start + unit];
                }
            }
        }

        for (unit, value) in hidden.iter_mut().enumerate() {
            *value = (*value + self.parameters[B1_START + unit]).tanh();
        }

        let mut logits = [0.0; VOCAB_SIZE];
        for (unit, hidden_value) in hidden.iter().enumerate() {
            let weight_start = W2_START + unit * VOCAB_SIZE;
            for (byte, value) in logits.iter_mut().enumerate() {
                *value += hidden_value * self.parameters[weight_start + byte];
            }
        }

        for (byte, value) in logits.iter_mut().enumerate() {
            *value += self.parameters[B2_START + byte];
        }

        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        for value in &mut logits {
            *value = (*value - max_logit).exp();
            total += *value;
        }
        for value in &mut logits {
            *value /= total;
        }

        (hidden, logits)
    }

    pub(crate) fn train_example(
        &mut self,
        context: &[u8; CONTEXT_SIZE],
        target: u8,
        gradient: &mut [f32],
    ) {
        let (hidden, probabilities) = self.forward(context);
        let target_index = target as usize;
        let mut output_gradient = probabilities;
        output_gradient[target_index] -= 1.0;

        let mut hidden_gradient = [0.0; HIDDEN_SIZE];
        for (unit, hidden_value) in hidden.iter().enumerate() {
            let weight_start = W2_START + unit * VOCAB_SIZE;
            for (byte, output_value) in output_gradient.iter().enumerate() {
                gradient[weight_start + byte] += output_value * hidden_value;
                hidden_gradient[unit] += self.parameters[weight_start + byte] * output_value;
            }
        }

        for (byte, output_value) in output_gradient.iter().enumerate() {
            gradient[B2_START + byte] += output_value;
        }

        for (unit, value) in hidden_gradient.iter_mut().enumerate() {
            *value *= 1.0 - hidden[unit] * hidden[unit];
            gradient[B1_START + unit] += *value;
        }

        for (position, byte) in context.iter().enumerate() {
            let embedding_start = EMBEDDING_START + *byte as usize * EMBEDDING_SIZE;
            for dimension in 0..EMBEDDING_SIZE {
                let input_index = position * EMBEDDING_SIZE + dimension;
                let weight_start = W1_START + input_index * HIDDEN_SIZE;
                let mut embedding_gradient = 0.0;
                for (unit, hidden_value) in hidden_gradient.iter().enumerate() {
                    gradient[weight_start + unit] +=
                        self.parameters[embedding_start + dimension] * hidden_value;
                    embedding_gradient += self.parameters[weight_start + unit] * hidden_value;
                }
                gradient[embedding_start + dimension] += embedding_gradient;
            }
        }
    }

    pub(crate) fn loss(&self, context: &[u8; CONTEXT_SIZE], target: u8) -> f32 {
        -self.probabilities(context)[target as usize].max(1e-12).ln()
    }

    pub(crate) fn parameter_count(&self) -> usize {
        self.parameters.len()
    }

    pub(crate) fn parameters_mut(&mut self) -> &mut [f32] {
        &mut self.parameters
    }

    pub(crate) fn save(&self, path: &str) -> io::Result<()> {
        let mut bytes = Vec::with_capacity(24 + PARAMETER_COUNT * 4);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(CONTEXT_SIZE as u32).to_le_bytes());
        bytes.extend_from_slice(&(EMBEDDING_SIZE as u32).to_le_bytes());
        bytes.extend_from_slice(&(HIDDEN_SIZE as u32).to_le_bytes());
        bytes.extend_from_slice(&(PARAMETER_COUNT as u32).to_le_bytes());
        for value in &self.parameters {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        fs::write(path, bytes)
    }

    pub(crate) fn load(path: &str) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|error| format!("cannot read model {path}: {error}"))?;
        if bytes.len() < 24 || &bytes[..8] != MAGIC {
            return Err(format!("{path} is not an x360-neural model"));
        }

        let context_size = read_u32(&bytes, 8)?;
        let embedding_size = read_u32(&bytes, 12)?;
        let hidden_size = read_u32(&bytes, 16)?;
        let parameter_count = read_u32(&bytes, 20)? as usize;
        if context_size != CONTEXT_SIZE as u32
            || embedding_size != EMBEDDING_SIZE as u32
            || hidden_size != HIDDEN_SIZE as u32
            || parameter_count != PARAMETER_COUNT
        {
            return Err(format!("{path} uses an unsupported model architecture"));
        }

        let expected_len = 24 + PARAMETER_COUNT * 4;
        if bytes.len() != expected_len {
            return Err(format!("{path} has an invalid model size"));
        }

        let mut parameters = Vec::with_capacity(PARAMETER_COUNT);
        for chunk in bytes[24..].chunks(4) {
            let value = f32::from_le_bytes(
                chunk
                    .try_into()
                    .map_err(|_| format!("{path} has a truncated model weight"))?,
            );
            if !value.is_finite() {
                return Err(format!("{path} contains invalid model weights"));
            }
            parameters.push(value);
        }

        Ok(Self { parameters })
    }

    pub(crate) fn sample(&self, context: &mut [u8; CONTEXT_SIZE], random: &mut Random) -> u8 {
        let probabilities = self.probabilities(context);
        let choice = random.unit();
        let mut cumulative = 0.0;
        for (byte, probability) in probabilities.iter().enumerate() {
            cumulative += probability;
            if choice <= cumulative {
                context.copy_within(1.., 0);
                context[CONTEXT_SIZE - 1] = byte as u8;
                return byte as u8;
            }
        }
        let byte = (VOCAB_SIZE - 1) as u8;
        context.copy_within(1.., 0);
        context[CONTEXT_SIZE - 1] = byte;
        byte
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| "truncated model header".to_string())?;
    let array: [u8; 4] = slice
        .try_into()
        .map_err(|_| "invalid model header integer".to_string())?;
    Ok(u32::from_le_bytes(array))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn model_round_trips_through_disk() {
        let model = Model::new(7);
        let path = env::temp_dir().join(format!("x360-neural-test-{}.model", std::process::id()));
        model.save(path.to_str().unwrap()).unwrap();
        let loaded = Model::load(path.to_str().unwrap()).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!(model.parameters, loaded.parameters);
    }

    #[test]
    fn forward_probabilities_sum_to_one() {
        let model = Model::new(9);
        let probabilities = model.probabilities(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let sum: f32 = probabilities.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(probabilities.iter().all(|value| *value >= 0.0));
    }
}
