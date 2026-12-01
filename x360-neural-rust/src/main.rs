mod cli;
mod corpus;
mod model;
mod trainer;

use std::process::ExitCode;

fn main() -> ExitCode {
    match cli::run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            eprintln!("Run `x360-neural help` for usage.");
            ExitCode::FAILURE
        }
    }
}
