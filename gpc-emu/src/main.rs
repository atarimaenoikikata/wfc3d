use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use gpc_emu::Emulator;

fn usage() -> ! {
    eprintln!(
        "usage:\n  gpc-emu run <sw_kernel.rawbinary> <handlers.h> <handler> [--send-word W ...] [--recv N] [--send-bytes HEX ...]\n  gpc-emu demo <fixture-dir>\n"
    );
    std::process::exit(2);
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    match args[0].as_str() {
        "run" => run_cli(&args[1..]),
        "demo" => demo(&args[1..]),
        _ => usage(),
    }
}

fn run_cli(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        usage();
    }
    let raw = PathBuf::from(&args[0]);
    let handlers_path = PathBuf::from(&args[1]);
    let handler = &args[2];

    let mut emu = Emulator::new();
    if let Err(e) = emu.def_handlers(&handlers_path) {
        eprintln!("failed to parse handlers: {e}");
        return ExitCode::from(1);
    }
    if let Err(e) = emu.load_swk_file(&raw) {
        eprintln!("failed to load sw-kernel: {e}");
        return ExitCode::from(1);
    }

    let mut send_words: Vec<u64> = Vec::new();
    let mut recv_count: Option<usize> = None;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--send-word" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                send_words.push(parse_u64(&args[i]).unwrap_or_else(|_| usage()));
            }
            "--recv" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                recv_count = Some(args[i].parse().unwrap_or_else(|_| usage()));
            }
            _ => usage(),
        }
        i += 1;
    }

    if let Err(e) = emu.start_handler(handler) {
        eprintln!("failed to start handler: {e}");
        return ExitCode::from(1);
    }
    if !send_words.is_empty() {
        emu.send_words(&send_words);
    }
    if let Some(n) = recv_count {
        let words = emu.recv_words(n);
        for w in words {
            println!("0x{w:016x}");
        }
    }
    let _ = emu.wait_ready(Duration::from_secs(5));
    ExitCode::SUCCESS
}

fn parse_u64(s: &str) -> Result<u64, ()> {
    if let Some(hex) = s.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).map_err(|_| ())
    } else {
        s.parse::<u64>().map_err(|_| ())
    }
}

fn demo(args: &[String]) -> ExitCode {
    use gpc_emu::example_hosts::{EXAMPLES, run_example};
    let names: Vec<&str> = if args.is_empty() {
        EXAMPLES.to_vec()
    } else {
        args.iter().map(String::as_str).collect()
    };
    let mut failed = false;
    for name in names {
        match run_example(name) {
            Ok(lines) => {
                println!("== {name}");
                for line in lines {
                    println!("{line}");
                }
            }
            Err(e) => {
                eprintln!("== {name}\nFAIL: {e}");
                failed = true;
            }
        }
    }
    if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
