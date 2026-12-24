//! Host-side reproductions of the course examples (edu01..edu09).
//!
//! The original examples use a C++ host linked against `liblnh64.so`.  These
//! functions speak the exact same message-queue protocol against our emulator
//! and load the unmodified RISC-V `sw_kernel.rawbinary` built from each
//! example.

use std::path::{Path, PathBuf};

use crate::Emulator;

pub const EXAMPLES: &[&str] = &[
    "edu01-gpc-hello",
    "edu02-key-fields",
    "edu03-btree-range",
    "edu04-message-processor",
    "edu05-message-processor-btree",
    "edu06-message-processor-range",
    "edu07-range-iterator",
    "edu08-long-key-iterator",
    "edu09-json-long-key",
    "sw-kernel-lib-tests",
];

pub fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn fixture(name: &str, file: &str) -> PathBuf {
    fixture_root().join(name).join(file)
}

fn emu_for(name: &str) -> Result<Emulator, String> {
    let mut emu = Emulator::new();
    emu.def_handlers(fixture(name, "gpc_handlers.h"))
        .map_err(|e| format!("{name}: def_handlers: {e}"))?;
    emu.load_swk_file(fixture(name, "sw_kernel.rawbinary"))
        .map_err(|e| format!("{name}: load_swk: {e}"))?;
    Ok(emu)
}

fn append_kv(batch: &mut Vec<u64>, key: &[u64], val: &[u64]) {
    batch.push((key.len() * 8) as u64);
    batch.extend_from_slice(key);
    batch.push((val.len() * 8) as u64);
    batch.extend_from_slice(val);
}

pub fn run_example(name: &str) -> Result<Vec<String>, String> {
    match name {
        "edu01-gpc-hello" | "edu01" => edu01(),
        "edu02-key-fields" | "edu02" => edu02(),
        "edu03-btree-range" | "edu03" => edu03(),
        "edu04-message-processor" | "edu04" => edu04(),
        "edu05-message-processor-btree" | "edu05" => edu05(),
        "edu06-message-processor-range" | "edu06" => edu06(),
        "edu07-range-iterator" | "edu07" => edu07(),
        "edu08-long-key-iterator" | "edu08" => edu08(),
        "edu09-json-long-key" | "edu09" => edu09(),
        "sw-kernel-lib-tests" => sw_kernel_lib_tests(),
        _ => Err(format!("unknown example: {name}")),
    }
}

fn edu01() -> Result<Vec<String>, String> {
    let emu = emu_for("edu01-gpc-hello")?;
    emu.start_handler("echo_mq")?;
    let message_lo = 0xDEAD_BEEF_DEAD_BEEFu64;
    let message_hi = 0x0123_4567_89AB_CDEFu64;
    emu.send_words(&[message_lo, message_hi]);
    let answer = emu.recv_words(2);
    if answer != vec![message_lo, message_hi] {
        return Err(format!("edu01: echo mismatch: {answer:x?}"));
    }
    emu.finish()?;
    Ok(vec!["echo uint128: PASS".into()])
}

fn edu02() -> Result<Vec<String>, String> {
    let emu = emu_for("edu02-key-fields")?;
    let local_id: u64 = 0xA1B2_C3D4;
    let category: u64 = 0x1357;
    let revision: u64 = 0x2468;
    let tenant: u64 = 0x89AB_CDEF;
    let kind: u64 = 0x55AA;
    let flags: u64 = 0x0F0F;
    let key: u128 = local_id as u128
        | ((category as u128) << 32)
        | ((revision as u128) << 48)
        | ((tenant as u128) << 64)
        | ((kind as u128) << 96)
        | ((flags as u128) << 112);
    emu.start_handler("inspect_key")?;
    emu.send_words(&[key as u64, (key >> 64) as u64]);
    let got = emu.recv_words(8);
    let expected = [local_id, category, revision, tenant, kind, flags];
    if got[0] != 0xED02001
        || &got[1..7] != expected
        || got[7] != key as u64
        || emu.recv_word() != (key >> 64) as u64
    {
        return Err(format!("edu02: unexpected reply: {got:x?}"));
    }
    emu.finish()?;
    Ok(vec!["key fields: PASS".into()])
}

fn edu03() -> Result<Vec<String>, String> {
    let emu = emu_for("edu03-btree-range")?;
    emu.start_handler("run_range_demo")?;
    if emu.recv_word() != 0xED03001 {
        return Err("edu03: bad status".into());
    }
    let count = emu.recv_word();
    if count != 4 {
        return Err(format!("edu03: expected 4 items, got {count}"));
    }
    let expected = [70u64, 40, 20, 10];
    for (i, item) in expected.iter().enumerate() {
        let got = emu.recv_words(2);
        if got != vec![*item, item * 10] {
            return Err(format!("edu03: record {i}: {got:?}"));
        }
    }
    if emu.recv_word() != 68 {
        return Err("edu03: stored count mismatch".into());
    }
    emu.finish()?;
    Ok(vec!["nsm range: PASS".into()])
}

fn edu04() -> Result<Vec<String>, String> {
    let emu = emu_for("edu04-message-processor")?;
    let mut batch = Vec::new();
    append_kv(&mut batch, &[42, 3], &[125000, 5]);
    emu.start_handler("store_and_fetch")?;
    emu.send_words(&batch);
    if emu.recv_word() != 0xED04001 {
        return Err("edu04: bad status".into());
    }
    if emu.recv_word() != 16 {
        return Err("edu04: bad key size".into());
    }
    if emu.recv_words(2) != vec![42, 3] {
        return Err("edu04: key mismatch".into());
    }
    if emu.recv_word() != 16 {
        return Err("edu04: bad value size".into());
    }
    if emu.recv_words(2) != vec![125000, 5] {
        return Err("edu04: value mismatch".into());
    }
    emu.finish()?;
    Ok(vec!["key: PASS".into(), "value: PASS".into(), "result: PASS".into()])
}

fn edu05() -> Result<Vec<String>, String> {
    let emu = emu_for("edu05-message-processor-btree")?;
    let count: u64 = 200;
    let target = count / 2;
    let mut batch = vec![count];
    for id in 0..count {
        append_kv(&mut batch, &[id, 3], &[id * 10, id % 16]);
    }
    append_kv(&mut batch, &[target, 3], &[target * 10, target % 16]);
    emu.start_handler("store_and_search")?;
    emu.send_words(&batch);
    if emu.recv_word() != 0xED05001 {
        return Err("edu05: bad status".into());
    }
    if emu.recv_word() != count {
        return Err("edu05: stored count mismatch".into());
    }
    let klen = emu.recv_word();
    let key = emu.recv_words((klen / 8) as usize);
    let vlen = emu.recv_word();
    let val = emu.recv_words((vlen / 8) as usize);
    if key != vec![target, 3] || val != vec![target * 10, target % 16] {
        return Err(format!("edu05: found record mismatch: {key:?} {val:?}"));
    }
    emu.finish()?;
    Ok(vec![
        format!("records: {count}"),
        "stored: PASS".into(),
        "found: PASS".into(),
        "key: PASS".into(),
        "value: PASS".into(),
        "result: PASS".into(),
    ])
}

fn range_batch(count: u64, target_tenant: u64, target_group: u32) -> Vec<u64> {
    let mut batch = vec![count];
    for item in 0..100u64 {
        let word1 = target_group as u64 | (target_tenant << 32);
        append_kv(&mut batch, &[item, word1], &[item * 10]);
    }
    for i in 100..count {
        let group = 100 + (i % 50) as u32;
        let tenant = 8 + (i / 50) % 8;
        let word1 = group as u64 | (tenant << 32);
        append_kv(&mut batch, &[i, word1], &[i * 10]);
    }
    batch
}

fn run_range_example(name: &str, ok_load: u64, ok_query: u64) -> Result<Vec<String>, String> {
    let emu = emu_for(name)?;
    let count: u64 = 200;
    let batch = range_batch(count, 7, 42);
    emu.start_handler("load_records")?;
    emu.send_words(&batch);
    if emu.recv_word() != ok_load || emu.recv_word() != count {
        return Err(format!("{name}: load failed"));
    }

    let mut query = Vec::new();
    append_kv(&mut query, &[u64::MAX, 42 | (7 << 32)], &[0]);
    emu.start_handler("range_query")?;
    emu.send_words(&query);
    if emu.recv_word() != ok_query {
        return Err(format!("{name}: query failed"));
    }
    let range_count = emu.recv_word();
    if range_count != 100 {
        return Err(format!("{name}: expected 100 items, got {range_count}"));
    }
    for i in 0..range_count {
        if emu.recv_word() != 16 {
            return Err(format!("{name}: bad key size at {i}"));
        }
        let key = emu.recv_words(2);
        if emu.recv_word() != 8 {
            return Err(format!("{name}: bad value size at {i}"));
        }
        let score = emu.recv_word();
        let expected = 99 - i;
        if key != vec![expected, 42 | (7 << 32)] || score != expected * 10 {
            return Err(format!("{name}: item {i} mismatch: {key:?} score={score}"));
        }
    }
    emu.finish()?;
    Ok(vec![format!("{name}: range PASS")])
}

fn edu06() -> Result<Vec<String>, String> {
    run_range_example("edu06-message-processor-range", 0xED06001, 0xED06002)
}

fn edu07() -> Result<Vec<String>, String> {
    run_range_example("edu07-range-iterator", 0xED07001, 0xED07002)
}

fn edu08() -> Result<Vec<String>, String> {
    let emu = emu_for("edu08-long-key-iterator")?;
    let count: u64 = 200;
    let mut batch = vec![count];
    for item in 0..100u64 {
        append_kv(&mut batch, &[item, 0, 42, 7], &[item * 10, item / 50]);
    }
    for item in 100..count {
        let group = 100 + item % 50;
        let tenant = 8 + (item / 50) % 10;
        append_kv(
            &mut batch,
            &[item, 0, group, tenant],
            &[item * 10, item / 50],
        );
    }
    emu.start_handler("load_records")?;
    emu.send_words(&batch);
    if emu.recv_word() != 0xED08001 || emu.recv_word() != count {
        return Err("edu08: load failed".into());
    }

    let mut query = Vec::new();
    append_kv(&mut query, &[u64::MAX, 0, 42, 7], &[0, 0]);
    emu.start_handler("range_query")?;
    emu.send_words(&query);
    if emu.recv_word() != 0xED08002 {
        return Err("edu08: query failed".into());
    }
    let range_count = emu.recv_word();
    if range_count != 100 {
        return Err(format!("edu08: expected 100 items, got {range_count}"));
    }
    for position in 0..range_count {
        emu.start_handler("range_item")?;
        let got = emu.recv_words(2);
        if got != vec![0xED08003, 99 - position] {
            return Err(format!("edu08: item {position} mismatch: {got:?}"));
        }
    }
    emu.start_handler("range_item")?;
    if emu.recv_words(2) != vec![0, 0] {
        return Err("edu08: end marker mismatch".into());
    }
    emu.finish()?;
    Ok(vec!["edu08: range PASS".into()])
}

fn send_json(emu: &Emulator, json: &str) {
    let bytes = json.as_bytes();
    let mut words = vec![bytes.len() as u64];
    for chunk in bytes.chunks(8) {
        let mut w = [0u8; 8];
        w[..chunk.len()].copy_from_slice(chunk);
        words.push(u64::from_le_bytes(w));
    }
    emu.send_words(&words);
}

fn access_document(emu: &Emulator, handler: &str, json: &str) -> Result<[u64; 4], String> {
    emu.start_handler(handler)?;
    send_json(emu, json);
    let v = emu.recv_words(4);
    Ok([v[0], v[1], v[2], v[3]])
}

fn edu09() -> Result<Vec<String>, String> {
    let emu = emu_for("edu09-json-long-key")?;
    emu.start_handler("reset_documents")?;
    if emu.recv_word() != 0xED09001 {
        return Err("edu09: reset failed".into());
    }
    let docs = [
        r#"{"id":17,"kind":"sensor","samples":[10,20,30]}"#,
        r#"{"id":23,"kind":"sensor","samples":[7,11]}"#,
        r#"{"id":31,"kind":"actuator","samples":[1]}"#,
    ];
    let ids = [17u64, 23, 31];
    let samples = [3u64, 2, 1];
    for i in 0..docs.len() {
        let r = access_document(&emu, "insert_document", docs[i])?;
        if r != [1, i as u64 + 1, ids[i], samples[i]] {
            return Err(format!("edu09: insert {i} mismatch: {r:?}"));
        }
    }
    let r = access_document(&emu, "insert_document", docs[0])?;
    if r[0] != 2 || r[1] != 1 || r[2] != 17 {
        return Err(format!("edu09: duplicate mismatch: {r:?}"));
    }
    for i in 0..docs.len() {
        let r = access_document(&emu, "lookup_document", docs[i])?;
        if r != [3, i as u64 + 1, ids[i], samples[i]] {
            return Err(format!("edu09: lookup {i} mismatch: {r:?}"));
        }
    }
    let other = r#"{"samples":[10,20,30], "kind":"sensor", "id":17}"#;
    let r = access_document(&emu, "lookup_document", other)?;
    if r[0] != 4 || r[1] != 0 {
        return Err(format!("edu09: byte-identity mismatch: {r:?}"));
    }
    let r = access_document(&emu, "insert_document", r#"{"id":99}"#)?;
    if r[0] != 0 {
        return Err(format!("edu09: invalid JSON mismatch: {r:?}"));
    }
    emu.finish()?;
    Ok(vec![
        "edu09: insert/duplicate/lookup/byte-identity/invalid PASS".into(),
    ])
}

fn sw_kernel_lib_tests() -> Result<Vec<String>, String> {
    let name = "sw-kernel-lib-tests";
    let emu = Emulator::new();
    emu.load_swk_file(fixture(name, "sw_kernel.rawbinary"))
        .map_err(|e| format!("{name}: load_swk: {e}"))?;
    emu.start(1)?;
    let failure = emu.recv_word();
    emu.finish()?;
    if failure != 0 {
        return Err(format!("LNH: FAIL, stage={failure}"));
    }
    Ok(vec!["LNH: PASS".into()])
}
