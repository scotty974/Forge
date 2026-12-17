//! `forge run pipeline.forge` : entraîne un pipeline sans ouvrir Forge Lab.

fn main() -> std::process::ExitCode {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    std::process::ExitCode::from(forge_studio::cli::main(&args))
}
