compile-rust:
  cd x360-neural-rust/ && cargo build --release

compile-nasm:
  cd x360-neural-asm/ && nasm .. unfinished