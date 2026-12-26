use gpc_emu::lnh::Lnh;

const REG_KEY_LO: u64 = 0x00;
const REG_KEY_HI: u64 = 0x08;
const REG_VAL_OR_GRLS_LO: u64 = 0x10;
const REG_GRLS_HI: u64 = 0x18;
const REG_CMD: u64 = 0x20;
const REG_CNTL: u64 = 0x28;

const RD_RESULT_KEY_LO: u64 = 0x00;
const RD_RESULT_KEY_HI: u64 = 0x08;
const RD_RESULT_VALUE: u64 = 0x10;
const RD_STATE: u64 = 0x18;
const RD_CARDINALITY: u64 = 0x20;
const RD_QUEUE_KEY_LO: u64 = 0x28;
const RD_QUEUE_KEY_HI: u64 = 0x30;
const RD_QUEUE_VALUE: u64 = 0x38;
const RD_QUEUE_STATUS: u64 = 0x40;
const RD_TSC: u64 = 0x48;
const RD_MBOX_BASE: u64 = 0x80;

const OP_INS: u8 = 0x2;
const OP_SEARCH: u8 = 0x5;
const OP_NUM: u8 = 0x7;
const OP_PAND: u8 = 0x9;
const OP_PNOT: u8 = 0xA;
const OP_LSEQ: u8 = 0xB;
const OP_LS: u8 = 0xC;
const OP_GREQ: u8 = 0xD;
const OP_GR: u8 = 0xE;
const OP_GRLS: u8 = 0x14;

const FLAG_QUEUE: u8 = 0x20;
const FLAG_QUEUE_RESET: u8 = 0x40;

const BASE_STATUS: u64 = (1 << 0) | (1 << 9);
const ERROR_FLAG: u64 = 1 << 1;
const MBOX_VFLAG_BASE: u64 = 32;

fn cmd(op: u8, str: u64) -> u64 {
    ((op as u64) << 9) | (str & 0x1ff)
}

fn mailbox_cmd(op: u8, str: u64, key_mreg: u64, val_mreg: u64, st_mreg: u64) -> u64 {
    (st_mreg << 22) | (val_mreg << 19) | (key_mreg << 16) | cmd(op, str)
}

fn set_key(l: &mut Lnh, key: u128) {
    l.write_reg(REG_KEY_LO, key as u64);
    l.write_reg(REG_KEY_HI, (key >> 64) as u64);
}

fn set_grls_key(l: &mut Lnh, key: u128) {
    l.write_reg(REG_VAL_OR_GRLS_LO, key as u64);
    l.write_reg(REG_GRLS_HI, (key >> 64) as u64);
}

fn insert(l: &mut Lnh, s: u8, key: u128, value: u64) {
    set_key(l, key);
    l.write_reg(REG_VAL_OR_GRLS_LO, value);
    l.write_reg(REG_CMD, cmd(OP_INS, s as u64));
    assert_eq!(l.read_reg(RD_STATE) & ERROR_FLAG, 0);
}

fn cardinality(l: &mut Lnh, s: u8) -> u64 {
    l.write_reg(REG_CMD, cmd(OP_NUM, s as u64));
    l.read_reg(RD_CARDINALITY)
}

fn search(l: &mut Lnh, s: u8, key: u128) -> Option<u64> {
    set_key(l, key);
    l.write_reg(REG_CMD, cmd(OP_SEARCH, s as u64));
    if l.read_reg(RD_STATE) & ERROR_FLAG != 0 {
        None
    } else {
        Some(l.read_reg(RD_RESULT_VALUE))
    }
}

fn assert_ok_result_zero(l: &mut Lnh) {
    assert_eq!(l.read_reg(RD_STATE) & ERROR_FLAG, 0);
    assert_eq!(l.read_reg(RD_RESULT_KEY_LO), 0);
    assert_eq!(l.read_reg(RD_RESULT_KEY_HI), 0);
    assert_eq!(l.read_reg(RD_RESULT_VALUE), 0);
}

fn assert_struct_contents(l: &mut Lnh, s: u8, keys: &[u128], values: &[u64]) {
    assert_eq!(keys.len(), values.len());
    assert_eq!(cardinality(l, s), keys.len() as u64);
    for &probe in &[10u128, 20, 30, 40, 999] {
        let idx = keys.iter().position(|&k| k == probe);
        let expected = idx.map(|i| values[i]);
        assert_eq!(search(l, s, probe), expected, "probe key {probe} in struct {s}");
    }
}

fn cut_setup() -> Lnh {
    let mut l = Lnh::new();
    insert(&mut l, 2, 10, 100);
    insert(&mut l, 2, 20, 200);
    insert(&mut l, 2, 30, 300);
    l
}

fn check_cut(op: u8, key: u128, expected_keys: &[u128], expected_vals: &[u64]) {
    let mut l = cut_setup();
    // Pre-populate the destination so replacement is observable.
    insert(&mut l, 3, 999, 999);

    set_key(&mut l, key);
    l.write_reg(REG_CMD, cmd(op, (2 << 3) | 3));
    assert_ok_result_zero(&mut l);
    assert_struct_contents(&mut l, 3, expected_keys, expected_vals);

    // The source structure must remain untouched.
    assert_struct_contents(&mut l, 2, &[10, 20, 30], &[100, 200, 300]);
}

#[test]
fn cut_ops_boundary_inclusivity() {
    check_cut(OP_LSEQ, 20, &[10, 20], &[100, 200]);
    check_cut(OP_LSEQ, 5, &[], &[]);
    check_cut(OP_LSEQ, 30, &[10, 20, 30], &[100, 200, 300]);

    check_cut(OP_LS, 20, &[10], &[100]);
    check_cut(OP_LS, 10, &[], &[]);
    check_cut(OP_LS, 31, &[10, 20, 30], &[100, 200, 300]);

    check_cut(OP_GREQ, 20, &[20, 30], &[200, 300]);
    check_cut(OP_GREQ, 30, &[30], &[300]);
    check_cut(OP_GREQ, 31, &[], &[]);

    check_cut(OP_GR, 20, &[30], &[300]);
    check_cut(OP_GR, 29, &[30], &[300]);
    check_cut(OP_GR, 30, &[], &[]);
}

#[test]
fn cut_ops_alias_destination_is_source() {
    let cases: &[(u8, u128, &[u128], &[u64])] = &[
        (OP_LSEQ, 20, &[10, 20], &[100, 200]),
        (OP_LS, 20, &[10], &[100]),
        (OP_GREQ, 20, &[20, 30], &[200, 300]),
        (OP_GR, 20, &[30], &[300]),
    ];
    for &(op, key, keys, vals) in cases {
        let mut l = cut_setup();
        set_key(&mut l, key);
        l.write_reg(REG_CMD, cmd(op, (2 << 3) | 2));
        assert_ok_result_zero(&mut l);
        assert_struct_contents(&mut l, 2, keys, vals);
    }
}

fn check_grls(lower: u128, upper: u128, expected_keys: &[u128], expected_vals: &[u64]) {
    let mut l = Lnh::new();
    insert(&mut l, 2, 10, 100);
    insert(&mut l, 2, 20, 200);
    insert(&mut l, 2, 30, 300);
    insert(&mut l, 2, 40, 400);
    insert(&mut l, 3, 999, 999);

    set_key(&mut l, lower);
    set_grls_key(&mut l, upper);
    l.write_reg(REG_CMD, cmd(OP_GRLS, (2 << 3) | 3));
    assert_ok_result_zero(&mut l);
    assert_struct_contents(&mut l, 3, expected_keys, expected_vals);
    assert_struct_contents(&mut l, 2, &[10, 20, 30, 40], &[100, 200, 300, 400]);
}

#[test]
fn grls_strict_bounds_and_empty_range() {
    check_grls(15, 35, &[20, 30], &[200, 300]);
    // Both bounds are strict: 20 and 40 are excluded.
    check_grls(20, 40, &[30], &[300]);
    check_grls(10, 40, &[20, 30], &[200, 300]);
    check_grls(5, 15, &[10], &[100]);
    check_grls(35, 45, &[40], &[400]);
    // Empty ranges.
    check_grls(30, 30, &[], &[]);
    check_grls(10, 10, &[], &[]);
    check_grls(40, 20, &[], &[]);
}

#[test]
fn grls_masks_both_keys_with_key_mask() {
    let mut l = Lnh::new();
    insert(&mut l, 2, 10, 100);
    insert(&mut l, 2, 20, 200);
    insert(&mut l, 2, 30, 300);
    insert(&mut l, 2, 40, 400);

    // Set bit 100 (above the 100-bit KEY_MASK) in both keys.
    let high_bit: u64 = 1 << (100 - 64);
    l.write_reg(REG_KEY_LO, 15);
    l.write_reg(REG_KEY_HI, high_bit);
    l.write_reg(REG_VAL_OR_GRLS_LO, 35);
    l.write_reg(REG_GRLS_HI, high_bit);
    l.write_reg(REG_CMD, cmd(OP_GRLS, (2 << 3) | 3));
    assert_ok_result_zero(&mut l);
    assert_struct_contents(&mut l, 3, &[20, 30], &[200, 300]);
}

#[test]
fn queue_reset_flag_clears_stale_queue_state() {
    let mut l = Lnh::new();
    insert(&mut l, 1, 0x1234, 0xabcd);

    // Leave a successful result in the queue.
    set_key(&mut l, 0x1234);
    l.write_reg(REG_CMD, cmd(OP_SEARCH | FLAG_QUEUE, 1));
    assert_eq!(l.read_reg(RD_QUEUE_KEY_LO), 0x1234);
    assert_eq!(l.read_reg(RD_QUEUE_KEY_HI), 0);
    assert_eq!(l.read_reg(RD_QUEUE_VALUE), 0xabcd);
    assert_eq!(l.read_reg(RD_QUEUE_STATUS), BASE_STATUS);

    // Leave a stale error in the queue.
    set_key(&mut l, 0x9999);
    l.write_reg(REG_CMD, cmd(OP_SEARCH | FLAG_QUEUE, 1));
    assert_eq!(l.read_reg(RD_QUEUE_STATUS) & ERROR_FLAG, ERROR_FLAG);
    assert_eq!(l.read_reg(RD_QUEUE_KEY_LO), 0);
    assert_eq!(l.read_reg(RD_QUEUE_VALUE), 0);

    // R-only variant resets queue state and does not write a new result.
    set_key(&mut l, 0x1234);
    l.write_reg(REG_CMD, cmd(OP_SEARCH | FLAG_QUEUE_RESET, 1));
    assert_eq!(l.read_reg(RD_STATE) & ERROR_FLAG, 0);
    assert_eq!(l.read_reg(RD_RESULT_KEY_LO), 0x1234);
    assert_eq!(l.read_reg(RD_RESULT_VALUE), 0xabcd);
    assert_eq!(l.read_reg(RD_QUEUE_KEY_LO), 0);
    assert_eq!(l.read_reg(RD_QUEUE_KEY_HI), 0);
    assert_eq!(l.read_reg(RD_QUEUE_VALUE), 0);
    assert_eq!(l.read_reg(RD_QUEUE_STATUS), BASE_STATUS);

    // Even a failing R-only command leaves the reset queue status.
    set_key(&mut l, 0x9999);
    l.write_reg(REG_CMD, cmd(OP_SEARCH | FLAG_QUEUE_RESET, 1));
    assert_eq!(l.read_reg(RD_STATE) & ERROR_FLAG, ERROR_FLAG);
    assert_eq!(l.read_reg(RD_QUEUE_STATUS), BASE_STATUS);
    assert_eq!(l.read_reg(RD_QUEUE_KEY_LO), 0);
    assert_eq!(l.read_reg(RD_QUEUE_VALUE), 0);
}

#[test]
fn queue_reset_and_store_flag_updates_queue() {
    let mut l = Lnh::new();
    insert(&mut l, 1, 10, 111);

    // Seed a stale error in the queue.
    set_key(&mut l, 99);
    l.write_reg(REG_CMD, cmd(OP_SEARCH | FLAG_QUEUE, 1));
    assert_eq!(l.read_reg(RD_QUEUE_STATUS) & ERROR_FLAG, ERROR_FLAG);

    // QR variant resets then stores the new result.
    set_key(&mut l, 10);
    l.write_reg(REG_CMD, cmd(OP_SEARCH | FLAG_QUEUE | FLAG_QUEUE_RESET, 1));
    assert_eq!(l.read_reg(RD_STATE) & ERROR_FLAG, 0);
    assert_eq!(l.read_reg(RD_QUEUE_KEY_LO), 10);
    assert_eq!(l.read_reg(RD_QUEUE_KEY_HI), 0);
    assert_eq!(l.read_reg(RD_QUEUE_VALUE), 111);
    assert_eq!(l.read_reg(RD_QUEUE_STATUS), BASE_STATUS);

    // A failing QR variant clears the old queued key/value and stores the
    // error status.
    set_key(&mut l, 99);
    l.write_reg(REG_CMD, cmd(OP_SEARCH | FLAG_QUEUE | FLAG_QUEUE_RESET, 1));
    assert_eq!(l.read_reg(RD_QUEUE_STATUS) & ERROR_FLAG, ERROR_FLAG);
    assert_eq!(l.read_reg(RD_QUEUE_KEY_LO), 0);
    assert_eq!(l.read_reg(RD_QUEUE_KEY_HI), 0);
    assert_eq!(l.read_reg(RD_QUEUE_VALUE), 0);
}

#[test]
fn mailbox_reset_bits_clear_valid_and_data() {
    let mut l = Lnh::new();
    insert(&mut l, 1, 10, 111);
    insert(&mut l, 1, 20, 222);

    // Populate mailboxes 0 (key), 1 (value), 2 (status).
    set_key(&mut l, 10);
    l.write_reg(REG_CMD, mailbox_cmd(OP_SEARCH, 1, 0, 1, 2));
    assert_eq!((l.read_reg(RD_STATE) >> MBOX_VFLAG_BASE) & 0xff, 0b111);
    assert_eq!(l.read_reg(RD_MBOX_BASE), 10);
    assert_eq!(l.read_reg(RD_MBOX_BASE + 2 * 8), 111);
    assert_eq!(l.read_reg(RD_MBOX_BASE + 4 * 8), BASE_STATUS);

    // RESET_MAILBOX_0 clears mailbox 0 valid bit and data only.
    l.write_reg(REG_CNTL, 1 << MBOX_VFLAG_BASE);
    assert_eq!((l.read_reg(RD_STATE) >> MBOX_VFLAG_BASE) & 0xff, 0b110);
    assert_eq!(l.read_reg(RD_MBOX_BASE), 0);
    assert_eq!(l.read_reg(RD_MBOX_BASE + 8), 0);
    assert_eq!(l.read_reg(RD_MBOX_BASE + 2 * 8), 111);
    assert_eq!(l.read_reg(RD_MBOX_BASE + 4 * 8), BASE_STATUS);

    // RESET_MAILBOX_2 clears mailbox 2, leaving mailbox 1 intact.
    l.write_reg(REG_CNTL, 1 << (MBOX_VFLAG_BASE + 2));
    assert_eq!((l.read_reg(RD_STATE) >> MBOX_VFLAG_BASE) & 0xff, 0b010);
    assert_eq!(l.read_reg(RD_MBOX_BASE + 4 * 8), 0);
    assert_eq!(l.read_reg(RD_MBOX_BASE + 4 * 8 + 8), 0);
    assert_eq!(l.read_reg(RD_MBOX_BASE + 2 * 8), 111);

    // Setting all RESET_MAILBOX_0..7 bits clears everything.
    l.write_reg(REG_CNTL, 0xff << MBOX_VFLAG_BASE);
    assert_eq!((l.read_reg(RD_STATE) >> MBOX_VFLAG_BASE) & 0xff, 0);
    assert_eq!(l.read_reg(RD_MBOX_BASE + 2 * 8), 0);
}

#[test]
fn cntl_reset_tsc_and_reset_spu_behavior_preserved() {
    let mut l = Lnh::new();
    insert(&mut l, 1, 10, 111);
    set_key(&mut l, 10);
    l.write_reg(REG_CMD, mailbox_cmd(OP_SEARCH, 1, 0, 1, 2));
    assert_eq!((l.read_reg(RD_STATE) >> MBOX_VFLAG_BASE) & 0xff, 0b111);

    l.tick();
    l.tick();
    assert_eq!(l.read_reg(RD_TSC), 2);

    // RESET_TSC (bit 52) resets the time counter but leaves data intact.
    l.write_reg(REG_CNTL, 1 << 52);
    assert_eq!(l.read_reg(RD_TSC), 0);
    assert_eq!(cardinality(&mut l, 1), 1);

    // RESET_SPU (bit 48) clears structures and mailbox valid flags.
    l.write_reg(REG_CNTL, 1 << 48);
    assert_eq!(cardinality(&mut l, 1), 0);
    assert_eq!((l.read_reg(RD_STATE) >> MBOX_VFLAG_BASE) & 0xff, 0);
}


#[test]
fn set_op_structure_order_quirks_are_emulated() {
    let mut l = Lnh::new();
    insert(&mut l, 5, 10, 100);
    insert(&mut l, 5, 20, 200);
    insert(&mut l, 3, 20, 300);

    // Self-AND with destination below source is corrupt on real hardware.
    l.write_reg(REG_CMD, cmd(OP_PAND, (5 << 6) | (5 << 3) | 2));
    assert_eq!(l.read_reg(RD_STATE) & ERROR_FLAG, ERROR_FLAG);

    // Self-AND with destination above source works.
    l.write_reg(REG_CMD, cmd(OP_PAND, (5 << 6) | (5 << 3) | 6));
    assert_eq!(l.read_reg(RD_STATE) & ERROR_FLAG, 0);
    assert_struct_contents(&mut l, 6, &[10, 20], &[100, 200]);

    // PNOT with destination below source is corrupt on real hardware.
    l.write_reg(REG_CMD, cmd(OP_PNOT, (3 << 6) | (5 << 3) | 2));
    assert_eq!(l.read_reg(RD_STATE) & ERROR_FLAG, ERROR_FLAG);

    // PNOT with destination above source is A \ B.
    l.write_reg(REG_CMD, cmd(OP_PNOT, (3 << 6) | (5 << 3) | 6));
    assert_eq!(l.read_reg(RD_STATE) & ERROR_FLAG, 0);
    assert_struct_contents(&mut l, 6, &[10], &[100]);

    // Distinct-source AND is fine for any destination index.
    l.write_reg(REG_CMD, cmd(OP_PAND, (3 << 6) | (5 << 3) | 2));
    assert_eq!(l.read_reg(RD_STATE) & ERROR_FLAG, 0);
    assert_struct_contents(&mut l, 2, &[20], &[200]);
}
