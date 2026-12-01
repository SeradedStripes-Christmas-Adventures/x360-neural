use std::env;
use std::fs;

use crate::corpus::Corpus;
use crate::model::{CONTEXT_SIZE, Model, Random};
use crate::trainer;

pub(crate) fn run() -> Result<(), String> {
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
    if inputs.is_empty() {
        return Err("train requires at least one input file".to_string());
    }

    let mut corpus = Corpus::load(&inputs)?;
    let (model, report) = trainer::train(&mut corpus, steps, seed, learning_rate)?;
    model
        .save(&output)
        .map_err(|error| format!("cannot save model {output}: {error}"))?;

    println!(
        "trained on {} non-empty file(s), {} bytes, {steps} steps",
        corpus.file_count(),
        corpus.total_bytes()
    );
    println!(
        "initial train cross-entropy: {:.4} nats/byte",
        report.initial_train_cross_entropy
    );
    println!(
        "final train cross-entropy: {:.4} nats/byte",
        report.final_train_cross_entropy
    );
    match report.validation_cross_entropy {
        Some(loss) => println!(
            "validation cross-entropy: {loss:.4} nats/byte ({} examples)",
            report.validation_examples
        ),
        None => println!("validation cross-entropy: unavailable (no held-out bytes)"),
    }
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

fn print_help() {
    println!("x360-neural - byte-level neural language model");
    println!();
    println!("Commands:");
    println!("  train --output MODEL [--steps N] [--seed N] [--learning-rate RATE] PATH...");
    println!("  sample --model MODEL --output FILE --bytes N [--seed N] [--seed-file FILE]");
}
