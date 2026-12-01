use crate::corpus::{Corpus, Example};
use crate::model::{Model, Random};

const MAX_TRAIN_EVALUATION_EXAMPLES: usize = 1_024;
const MAX_VALIDATION_EXAMPLES: usize = 2_048;

pub(crate) struct TrainingReport {
    pub(crate) initial_train_cross_entropy: f32,
    pub(crate) final_train_cross_entropy: f32,
    pub(crate) validation_cross_entropy: Option<f32>,
    pub(crate) validation_examples: usize,
}

pub(crate) fn train(
    corpus: &mut Corpus,
    steps: usize,
    seed: u64,
    learning_rate: f32,
) -> Result<(Model, TrainingReport), String> {
    if steps == 0 {
        return Err("training steps must be greater than zero".to_string());
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err("learning rate must be a positive finite number".to_string());
    }

    let training_examples = corpus.training_examples(MAX_TRAIN_EVALUATION_EXAMPLES)?;
    let validation_examples = corpus.validation_examples(MAX_VALIDATION_EXAMPLES)?;
    let mut model = Model::new(seed);
    let initial_train_cross_entropy = average_loss(&model, &training_examples);
    let mut random = Random::new(seed ^ 0x9e3779b97f4a7c15);
    let mut first_moment = vec![0.0; model.parameter_count()];
    let mut second_moment = vec![0.0; model.parameter_count()];
    let mut gradient = vec![0.0; model.parameter_count()];
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let epsilon = 1e-8_f32;

    for step in 1..=steps {
        let example = corpus.sample_training(&mut random)?;
        gradient.fill(0.0);
        model.train_example(&example.context, example.target, &mut gradient);

        let step_f = step as f32;
        let correction1 = 1.0 - beta1.powf(step_f);
        let correction2 = 1.0 - beta2.powf(step_f);
        for parameter in 0..model.parameter_count() {
            first_moment[parameter] =
                beta1 * first_moment[parameter] + (1.0 - beta1) * gradient[parameter];
            second_moment[parameter] = beta2 * second_moment[parameter]
                + (1.0 - beta2) * gradient[parameter] * gradient[parameter];
            let first = first_moment[parameter] / correction1;
            let second = second_moment[parameter] / correction2;
            model.parameters_mut()[parameter] -= learning_rate * first / (second.sqrt() + epsilon);
        }
    }

    let final_train_cross_entropy = average_loss(&model, &training_examples);
    let validation_cross_entropy = if validation_examples.is_empty() {
        None
    } else {
        Some(average_loss(&model, &validation_examples))
    };
    let report = TrainingReport {
        initial_train_cross_entropy,
        final_train_cross_entropy,
        validation_cross_entropy,
        validation_examples: validation_examples.len(),
    };
    Ok((model, report))
}

fn average_loss(model: &Model, examples: &[Example]) -> f32 {
    let loss_sum: f32 = examples
        .iter()
        .map(|example| model.loss(&example.context, example.target))
        .sum();
    loss_sum / examples.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::fs;

    #[test]
    fn training_learns_a_repeating_byte_pattern() {
        let pattern = [11, 37, 83, 149];
        let bytes: Vec<u8> = (0..800)
            .map(|index| pattern[index % pattern.len()])
            .collect();
        let path = env::temp_dir().join(format!(
            "x360-neural-trainer-test-{}.bin",
            std::process::id()
        ));
        fs::write(&path, bytes).unwrap();
        let inputs = vec![path.to_string_lossy().to_string()];
        let mut corpus = Corpus::load(&inputs).unwrap();
        let (model, report) = train(&mut corpus, 1_000, 42, 0.001).unwrap();
        let validation_examples = corpus.validation_examples(MAX_VALIDATION_EXAMPLES).unwrap();
        let initial_validation = {
            let initial_model = Model::new(42);
            average_loss(&initial_model, &validation_examples)
        };
        let final_validation = average_loss(&model, &validation_examples);

        assert!(report.final_train_cross_entropy < report.initial_train_cross_entropy);
        assert!(final_validation < initial_validation);
        drop(corpus);
        fs::remove_file(path).unwrap();
    }
}
