use std::env;
use std::fs;
use std::io;
use std::process::ExitCode;

const VOCAB_SIZE: usize = 256;
const CONTEXT_SIZE: usize = 8;
const EMBEDDING_SIZE: usize = 16;
const HIDDEN_SIZE: usize = 64;
const MAGIC: &[u8; 8] = b"X360NLM1";

const EMBEDDING_START: usize = 0;
const W1_START: usize = VOCAB_SIZE * EMBEDDING_SIZE;
const B1_START: usize = W1_START + CONTEXT_SIZE * EMBEDDING_SIZE * HIDDEN_SIZE;
const W2_START: usize = B1_START + HIDDEN_SIZE;
const B2_START: usize = W2_START + HIDDEN_SIZE * VOCAB_SIZE;
const PARAMETER_COUNT: usize = B2_START + VOCAB_SIZE;

struct Model {
    parameters: Vec<f32>,
}

struct Random(u64);

impl Random {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn index(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1_u32 << 24) as f32
    }
}

impl Model {
    fn new(seed: u64) -> Self {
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

    fn train_example(
        &mut self,
        context: &[u8; CONTEXT_SIZE],
        target: u8,
        gradient: &mut [f32],
    ) -> f32 {
        let (hidden, probabilities) = self.forward(context);
        let target_index = target as usize;
        let loss = -probabilities[target_index].max(1e-12).ln();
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

        loss
    }

    fn save(&self, path: &str) -> io::Result<()> {
        let mut bytes = Vec::with_capacity(28 + PARAMETER_COUNT * 4);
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

    fn load(path: &str) -> Result<Self, String> {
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
            let value = f32::from_le_bytes(chunk.try_into().expect("four-byte chunk"));
            if !value.is_finite() {
                return Err(format!("{path} contains invalid model weights"));
            }
            parameters.push(value);
        }

        Ok(Self { parameters })
    }

    fn sample(&self, context: &mut [u8; CONTEXT_SIZE], random: &mut Random) -> u8 {
        let (_, probabilities) = self.forward(context);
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
    Ok(u32::from_le_bytes(
        slice.try_into().expect("four-byte slice"),
    ))
}

fn train(args: &[String]) -> Result<(), String> {
    let mut output = None;
    let mut steps = 10_000_usize;
    let mut seed = 1_u64;
    let mut learning_rate = 0.001_f32;
    let mut inputs = Vec::new();
    let mut index = 0;

    while index < args.len() {
        match args[index].as_str() {
            "--output" => output = Some(value_after(args, &mut index, "--output")?),
            "--steps" => {
                steps = parse_value(&value_after(args, &mut index, "--steps")?, "--steps")?
            }
            "--seed" => seed = parse_value(&value_after(args, &mut index, "--seed")?, "--seed")?,
            "--learning-rate" => {
                learning_rate = parse_value(
                    &value_after(args, &mut index, "--learning-rate")?,
                    "--learning-rate",
                )?
            }
            option if option.starts_with("--") => {
                return Err(format!("unknown train option: {option}"));
            }
            path => inputs.push(path.to_string()),
        }
        index += 1;
    }

    let output = output.ok_or("train requires --output MODEL")?;
    if steps == 0 {
        return Err("--steps must be greater than zero".to_string());
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err("--learning-rate must be a positive finite number".to_string());
    }
    if inputs.is_empty() {
        return Err("train requires at least one input file".to_string());
    }

    let mut files = Vec::new();
    let mut total_bytes = 0_usize;
    for path in &inputs {
        let bytes =
            fs::read(path).map_err(|error| format!("cannot read input file {path}: {error}"))?;
        total_bytes += bytes.len();
        if !bytes.is_empty() {
            files.push(bytes);
        }
    }
    if total_bytes == 0 {
        return Err("training files are empty".to_string());
    }

    let mut model = Model::new(seed);
    let mut random = Random::new(seed ^ 0x9e3779b97f4a7c15);
    let mut first_moment = vec![0.0; PARAMETER_COUNT];
    let mut second_moment = vec![0.0; PARAMETER_COUNT];
    let mut gradient = vec![0.0; PARAMETER_COUNT];
    let total_training_bytes: usize = files.iter().map(Vec::len).sum();
    let mut loss_sum = 0.0;
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let epsilon = 1e-8_f32;

    for step in 1..=steps {
        let mut offset = random.index(total_training_bytes);
        let mut file_index = 0;
        while offset >= files[file_index].len() {
            offset -= files[file_index].len();
            file_index += 1;
        }
        let file = &files[file_index];
        let mut context = [0; CONTEXT_SIZE];
        for (position, value) in context.iter_mut().enumerate() {
            let distance = CONTEXT_SIZE - position;
            if offset >= distance {
                *value = file[offset - distance];
            }
        }
        let target = file[offset];

        gradient.fill(0.0);
        loss_sum += model.train_example(&context, target, &mut gradient);
        let step_f = step as f32;
        let correction1 = 1.0 - beta1.powf(step_f);
        let correction2 = 1.0 - beta2.powf(step_f);
        for parameter in 0..PARAMETER_COUNT {
            first_moment[parameter] =
                beta1 * first_moment[parameter] + (1.0 - beta1) * gradient[parameter];
            second_moment[parameter] = beta2 * second_moment[parameter]
                + (1.0 - beta2) * gradient[parameter] * gradient[parameter];
            let first = first_moment[parameter] / correction1;
            let second = second_moment[parameter] / correction2;
            model.parameters[parameter] -= learning_rate * first / (second.sqrt() + epsilon);
        }
    }

    model
        .save(&output)
        .map_err(|error| format!("cannot save model {output}: {error}"))?;
    println!(
        "trained on {} file(s), {total_bytes} bytes, {steps} steps",
        inputs.len()
    );
    println!("average training loss: {:.4}", loss_sum / steps as f32);
    println!("saved model to {output}");
    Ok(())
}

fn sample(args: &[String]) -> Result<(), String> {
    let mut model_path = None;
    let mut output = None;
    let mut seed_file = None;
    let mut byte_count = None;
    let mut seed = 1_u64;
    let mut index = 0;

    while index < args.len() {
        match args[index].as_str() {
            "--model" => model_path = Some(value_after(args, &mut index, "--model")?),
            "--output" => output = Some(value_after(args, &mut index, "--output")?),
            "--seed-file" => seed_file = Some(value_after(args, &mut index, "--seed-file")?),
            "--bytes" => {
                byte_count = Some(parse_value(
                    &value_after(args, &mut index, "--bytes")?,
                    "--bytes",
                )?)
            }
            "--seed" => seed = parse_value(&value_after(args, &mut index, "--seed")?, "--seed")?,
            option => return Err(format!("unknown sample option: {option}")),
        }
        index += 1;
    }

    let model_path = model_path.ok_or("sample requires --model MODEL")?;
    let output = output.ok_or("sample requires --output FILE")?;
    let byte_count = byte_count.ok_or("sample requires --bytes COUNT")?;
    let model = Model::load(&model_path)?;
    let mut context = [0; CONTEXT_SIZE];
    if let Some(path) = seed_file {
        let seed_bytes =
            fs::read(&path).map_err(|error| format!("cannot read seed file {path}: {error}"))?;
        let start = seed_bytes.len().saturating_sub(CONTEXT_SIZE);
        let prompt = &seed_bytes[start..];
        context[CONTEXT_SIZE - prompt.len()..].copy_from_slice(prompt);
    }

    let mut random = Random::new(seed);
    let mut generated = Vec::with_capacity(byte_count);
    for _ in 0..byte_count {
        generated.push(model.sample(&mut context, &mut random));
    }
    fs::write(&output, generated)
        .map_err(|error| format!("cannot write output file {output}: {error}"))?;
    println!("wrote {byte_count} sampled bytes to {output}");
    Ok(())
}

fn value_after(args: &[String], index: &mut usize, option: &str) -> Result<String, String> {
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| format!("{option} requires a value"))
}

fn parse_value<T: std::str::FromStr>(value: &str, option: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("invalid value for {option}: {value}"))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("train") => train(&args[1..]),
        Some("sample") => sample(&args[1..]),
        Some("help") | Some("--help") | Some("-h") | None => {
            print_help();
            Ok(())
        }
        Some(command) => Err(format!("unknown command: {command}")),
    }
}

fn print_help() {
    println!("x360-neural - byte-level neural language model");
    println!();
    println!("Commands:");
    println!("  train --output MODEL [--steps N] [--seed N] [--learning-rate RATE] FILE...");
    println!("  sample --model MODEL --output FILE --bytes N [--seed N] [--seed-file FILE]");
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            eprintln!("Run `x360-neural help` for usage.");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let (_, probabilities) = model.forward(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let sum: f32 = probabilities.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(probabilities.iter().all(|value| *value >= 0.0));
    }
}
