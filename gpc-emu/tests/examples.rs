use gpc_emu::example_hosts::{EXAMPLES, run_example};

#[test]
fn simple_examples() {
    for name in EXAMPLES {
        let lines = run_example(name).unwrap_or_else(|e| panic!("{e}"));
        for line in lines {
            println!("{line}");
        }
    }
}
