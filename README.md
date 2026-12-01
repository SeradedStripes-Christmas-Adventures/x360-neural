# x360-neural

Game-specific neural lossless compression for Xbox360 Games

X360 Neural is an experimental research project exploring whether game-specific neural networks can achieve better lossless compresison ratios than conventional compression algorithms.

The initial focus is Xbox 360 game data, starting and stopping with native Xbox 360 GOD (Games on Demand) files.

## Objectives

- [ ] Develop game-specific neural compression models
- [ ] Explore byte-level and bit level probability prediction
- [ ] Experiment with neural entrophy modelling and arithmetic coding
- [ ] Achieve exact, lossless reconstruction of original game data
- [ ] Benchmark against established compression algorithms
- [ ] Minimize total storage requirements, incl. model weights and metadata

## Stack

Rust for most things. NASM assembly for performance critical components.  
This is a linux x86-64 targeting system, if on something else then use docker.  
If on arm then please consider [this](https://en.wikipedia.org/wiki/No)

## Aproach

Rather than relying exclusively on conventional dictionary-based compression, X360 Neural uses neural networks trained specifically on individiual games

Each game will have its own dedicated model, allowing the compresison process to exploit patterns and statistical properties unique to that specific game.

Example model naming:
```
Guitar Hero - Greatest Hits LLM v1.0.0
```
Models are intended to work alongside a deterministic entropy encoder to ensure exact reconstruction

## Compatibility

Planned formats are Xbox 360 GOD files, Possible ISO support may happen in the future.  
Demo games are planned for after GOD files.

## Research Priorities

- [] Compression ratio
- [] Exact reconstruction
- [] Model storage overhead
- [] Decompression performance
- [] Memory consumption
- [] Training cost

All compression results must account for the complete storage footprint, including neural model weights.

## Integrity

X360 Neural follows a project wide 512 bit policy.

SHA-512 is used for integrity verification, model identification and archive validation.
Reconstruction correctness is additionally verified through byte-for-byte comparison

## Philosophy

Why settle for conventional compresison when you can spend an unreasonable and stupid amount of computational resources on something else?
