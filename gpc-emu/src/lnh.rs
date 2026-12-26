//! Software model of the Leonhard (LNH) structural processor.
//!
//! The real LNH is a set of eight ordered key/value structures accessed
//! through a small register interface.  We model the command semantics used
//! by `lnh64.c` (sync, queued and mailbox variants) with `BTreeMap`s.

use std::collections::BTreeMap;

pub const SPU_READY_FLAG: u32 = 0;
pub const SPU_ERROR_FLAG: u32 = 1;
pub const SPU_ALL_DONE: u32 = 9;
pub const MBOX_VFLAG_BASE: u32 = 32;

const BASE_STATUS: u64 = (1u64 << SPU_READY_FLAG) | (1u64 << SPU_ALL_DONE);
const KEY_MASK: u128 = (1u128 << 100) - 1;

// Command codes (low 5 bits of the operation field).
const OP_NOP: u8 = 0x0;
const OP_DEL: u8 = 0x1;
const OP_INS: u8 = 0x2;
const OP_FST: u8 = 0x3;
const OP_LST: u8 = 0x4;
const OP_SEARCH: u8 = 0x5;
const OP_SQUIZ: u8 = 0x6;
const OP_NUM: u8 = 0x7;
const OP_POR: u8 = 0x8;
const OP_PAND: u8 = 0x9;
const OP_PNOT: u8 = 0xA;
const OP_LSEQ: u8 = 0xB;
const OP_LS: u8 = 0xC;
const OP_GREQ: u8 = 0xD;
const OP_GR: u8 = 0xE;
const OP_DELSTR: u8 = 0xF;
const OP_NEXT: u8 = 0x10;
const OP_PREV: u8 = 0x11;
const OP_NSM: u8 = 0x12;
const OP_NGR: u8 = 0x13;
const OP_GRLS: u8 = 0x14;

const LNH_CMD_SHIFT: u32 = 9; // 3 * lnh_s
const MBOX_KEY_SHIFT: u32 = 16; // 7 + 3 * lnh_s
const MBOX_VAL_SHIFT: u32 = 19;
const MBOX_ST_SHIFT: u32 = 22;
const MBOX_FAKE_ID: usize = 7;

#[derive(Clone)]
pub struct Lnh {
    structs: [BTreeMap<u128, u64>; 8],
    key_lo: u64,
    key_hi: u64,
    val_or_grls_lo: u64,
    grls_hi: u64,

    result_key: u128,
    result_value: u64,
    last_error: bool,
    cardinality: u64,

    queue_key: u128,
    queue_value: u64,
    queue_status: u64,

    mailbox: [[u64; 2]; 8],
    mailbox_valid: u8,

    tsc: u64,
    csc: u64,
}

impl Default for Lnh {
    fn default() -> Self {
        Self::new()
    }
}

impl Lnh {
    pub fn new() -> Self {
        Self {
            structs: std::array::from_fn(|_| BTreeMap::new()),
            key_lo: 0,
            key_hi: 0,
            val_or_grls_lo: 0,
            grls_hi: 0,
            result_key: 0,
            result_value: 0,
            last_error: false,
            cardinality: 0,
            queue_key: 0,
            queue_value: 0,
            queue_status: BASE_STATUS,
            mailbox: [[0; 2]; 8],
            mailbox_valid: 0,
            tsc: 0,
            csc: 0,
        }
    }

    pub fn tick(&mut self) {
        self.tsc = self.tsc.wrapping_add(1);
        self.csc = self.csc.wrapping_add(1);
    }

    fn current_key(&self) -> u128 {
        (((self.key_hi as u128) << 64) | self.key_lo as u128) & KEY_MASK
    }

    fn grls_key(&self) -> u128 {
        (((self.grls_hi as u128) << 64) | self.val_or_grls_lo as u128) & KEY_MASK
    }

    fn status_word(&self) -> u64 {
        let mut s = BASE_STATUS;
        if self.last_error {
            s |= 1u64 << SPU_ERROR_FLAG;
        }
        s
    }

    fn state_reg(&self) -> u64 {
        let mut s = self.status_word();
        s |= (self.mailbox_valid as u64) << MBOX_VFLAG_BASE;
        s
    }

    fn set_result(&mut self, ok: bool, key: u128, value: u64) {
        self.last_error = !ok;
        self.result_key = key;
        self.result_value = value;
    }

    fn write_mailbox(&mut self, id: usize, lo: u64, hi: u64) {
        if id >= 8 {
            return;
        }
        self.mailbox[id] = [lo, hi];
        self.mailbox_valid |= 1 << id;
    }

    /// Execute a write to CMD2LNH.
    fn execute(&mut self, cmd: u64) {
        let str_idx = (cmd & 0x7) as usize;
        let op_raw = ((cmd >> LNH_CMD_SHIFT) & 0x7f) as u8;
        let op = op_raw & 0x1f;
        let is_queue = (op_raw & 0x20) != 0;
        let reset_queue = (op_raw & 0x40) != 0;
        let key_mreg = ((cmd >> MBOX_KEY_SHIFT) & 0x7) as usize;
        let val_mreg = ((cmd >> MBOX_VAL_SHIFT) & 0x7) as usize;
        let st_mreg = ((cmd >> MBOX_ST_SHIFT) & 0x7) as usize;
        let is_mailbox = (cmd >> MBOX_KEY_SHIFT) != 0;

        let key = self.current_key();
        let value = self.val_or_grls_lo;

        if reset_queue {
            // `*R` / `*QR` variants reset the queued result state before
            // executing the command.
            self.queue_key = 0;
            self.queue_value = 0;
            self.queue_status = BASE_STATUS;
        }

        let mut ok = true;
        let mut res_key = 0u128;
        let mut res_val = 0u64;
        let mut extra_cardinality: Option<u64> = None;

        match op {
            OP_NOP | OP_NUM => {
                self.cardinality = self.structs[str_idx].len() as u64;
                extra_cardinality = Some(self.cardinality);
            }
            OP_INS => {
                // The hardware insert is an upsert for our purposes.
                self.structs[str_idx].insert(key, value);
                res_key = key;
                res_val = value;
            }
            OP_DEL => {
                let existed = self.structs[str_idx].remove(&key).is_some();
                ok = existed;
                res_key = key;
            }
            OP_DELSTR => {
                self.structs[str_idx].clear();
            }
            OP_SQUIZ => {
                // Compaction is a no-op for the BTreeMap model.
            }
            OP_SEARCH => {
                if let Some(v) = self.structs[str_idx].get(&key) {
                    res_key = key;
                    res_val = *v;
                } else {
                    ok = false;
                }
            }
            OP_NSM => {
                // Greatest key strictly less than the query key.
                if let Some((&k, &v)) = self.structs[str_idx].range(..key).next_back() {
                    res_key = k;
                    res_val = v;
                } else {
                    ok = false;
                }
            }
            OP_NGR => {
                // Smallest key strictly greater than the query key.
                if let Some((&k, &v)) = self.structs[str_idx].range((std::ops::Bound::Excluded(key), std::ops::Bound::Unbounded)).next() {
                    res_key = k;
                    res_val = v;
                } else {
                    ok = false;
                }
            }
            OP_NEXT => {
                if let Some((&k, &v)) = self.structs[str_idx].range((std::ops::Bound::Excluded(key), std::ops::Bound::Unbounded)).next() {
                    res_key = k;
                    res_val = v;
                } else {
                    ok = false;
                }
            }
            OP_PREV => {
                if let Some((&k, &v)) = self.structs[str_idx].range(..key).next_back() {
                    res_key = k;
                    res_val = v;
                } else {
                    ok = false;
                }
            }
            OP_FST => {
                if let Some((&k, &v)) = self.structs[str_idx].iter().next() {
                    res_key = k;
                    res_val = v;
                } else {
                    ok = false;
                }
            }
            OP_LST => {
                if let Some((&k, &v)) = self.structs[str_idx].iter().next_back() {
                    res_key = k;
                    res_val = v;
                } else {
                    ok = false;
                }
            }
            OP_POR | OP_PAND | OP_PNOT => {
                // Command layout from lnh64.c:
                //   str = (B << 2*lnh_s) | (A << lnh_s) | R
                // with lnh_s = 3, so R is already str_idx.
                let a = ((cmd >> 3) & 0x7) as usize;
                let b = ((cmd >> 6) & 0x7) as usize;
                if a >= 8 || b >= 8 || str_idx >= 8 {
                    ok = false;
                } else if (op == OP_PAND && a == b && str_idx < a)
                    || (op == OP_PNOT && str_idx < a)
                {
                    // Observed on real GPC hardware: self-AND with the
                    // destination structure index below the source, and PNOT
                    // with R < A, return success but leave a corrupt tree
                    // (duplicated/truncated records).  The ideal BTreeMap
                    // cannot represent that corruption; report an error
                    // instead so code that relies on these patterns fails in
                    // the emulator too.  The kernel avoids both cases.
                    ok = false;
                } else {
                    // Key-set algebra; on overlapping keys values come from A
                    // (matches the observed hardware behaviour and the
                    // kernel's OR/AND/NOT composition rules).
                    let sa = self.structs[a].clone();
                    let sb = self.structs[b].clone();
                    let mut out = BTreeMap::new();
                    match op {
                        OP_PAND => {
                            for (k, v) in sa.iter() {
                                if sb.contains_key(k) {
                                    out.insert(*k, *v);
                                }
                            }
                        }
                        OP_PNOT => {
                            for (k, v) in sa.iter() {
                                if !sb.contains_key(k) {
                                    out.insert(*k, *v);
                                }
                            }
                        }
                        OP_POR => {
                            out = sb;
                            for (k, v) in sa.iter() {
                                out.insert(*k, *v);
                            }
                        }
                        _ => unreachable!(),
                    }
                    self.structs[str_idx] = out;
                    self.cardinality = self.structs[str_idx].len() as u64;
                    extra_cardinality = Some(self.cardinality);
                }
            }
            OP_LSEQ | OP_LS | OP_GREQ | OP_GR | OP_GRLS => {
                // Command layout from lnh64.c:
                //   str = (A << lnh_s) | R
                // with lnh_s = 3, so A is in bits 3..5 and R is str_idx.
                let a = ((cmd >> 3) & 0x7) as usize;
                if a >= 8 || str_idx >= 8 {
                    ok = false;
                } else {
                    // Snapshot the source so R == A is safe.
                    let src = self.structs[a].clone();
                    let mut out = BTreeMap::new();
                    match op {
                        OP_LSEQ => {
                            for (k, v) in src.range(..=key) {
                                out.insert(*k, *v);
                            }
                        }
                        OP_LS => {
                            for (k, v) in src.range(..key) {
                                out.insert(*k, *v);
                            }
                        }
                        OP_GREQ => {
                            for (k, v) in src.range(key..) {
                                out.insert(*k, *v);
                            }
                        }
                        OP_GR => {
                            for (k, v) in src.range((
                                std::ops::Bound::Excluded(key),
                                std::ops::Bound::Unbounded,
                            )) {
                                out.insert(*k, *v);
                            }
                        }
                        OP_GRLS => {
                            // GRLS keeps first_bound < key < second_bound.
                            let upper = self.grls_key();
                            if key < upper {
                                for (k, v) in src.range((
                                    std::ops::Bound::Excluded(key),
                                    std::ops::Bound::Excluded(upper),
                                )) {
                                    out.insert(*k, *v);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                    self.structs[str_idx] = out;
                    self.cardinality = self.structs[str_idx].len() as u64;
                    extra_cardinality = Some(self.cardinality);
                }
            }
            _ => {
                ok = false;
            }
        }

        self.set_result(ok, res_key, res_val);

        if is_queue {
            self.queue_key = res_key;
            self.queue_value = res_val;
            self.queue_status = self.status_word();
        }

        if is_mailbox {
            let status = self.status_word();
            if key_mreg != MBOX_FAKE_ID {
                self.write_mailbox(key_mreg, res_key as u64, (res_key >> 64) as u64);
            }
            if val_mreg != MBOX_FAKE_ID {
                self.write_mailbox(val_mreg, res_val, 0);
            }
            if st_mreg != MBOX_FAKE_ID {
                self.write_mailbox(st_mreg, status, 0);
            } else if op == OP_NOP || op == OP_NUM {
                // lnh_get_numm() uses fake mailbox 7 and reads cardinality
                // from the high 32 bits of word 14.
                if let Some(card) = extra_cardinality {
                    self.write_mailbox(MBOX_FAKE_ID, (card << 32) | status, 0);
                }
            }
        }
    }

    /// Byte offset relative to AXL4LNH64_BASE.
    pub fn read_reg(&mut self, offset: u64) -> u64 {
        match offset {
            0x00 => self.result_key as u64,
            0x08 => (self.result_key >> 64) as u64,
            0x10 => self.result_value,
            0x18 => self.state_reg(),
            0x20 => self.cardinality,
            0x28 => self.queue_key as u64,
            0x30 => (self.queue_key >> 64) as u64,
            0x38 => self.queue_value,
            0x40 => self.queue_status,
            0x48 => self.tsc,
            0x50 => self.csc,
            0x58..=0x70 => 0,
            0x80..=0x100 => {
                let word = ((offset - 0x80) / 8) as usize;
                if word >= 16 {
                    return 0;
                }
                let id = word / 2;
                let half = word % 2;
                let v = self.mailbox[id][half];
                if half == 1 {
                    // Reading the high half consumes the mailbox (valid flag
                    // is cleared), matching lnh_receive_mailbox_result().
                    self.mailbox_valid &= !(1 << id);
                }
                v
            }
            _ => 0,
        }
    }

    pub fn write_reg(&mut self, offset: u64, value: u64) {
        match offset {
            0x00 => self.key_lo = value,
            0x08 => self.key_hi = value,
            0x10 => self.val_or_grls_lo = value,
            0x18 => self.grls_hi = value,
            0x20 => self.execute(value),
            0x28 => {
                // LNH_CNTL: bits 32..39 are RESET_MAILBOX_0..7.
                let reset_mbox = ((value >> MBOX_VFLAG_BASE) & 0xff) as u8;
                if reset_mbox != 0 {
                    for id in 0..8 {
                        if reset_mbox & (1 << id) != 0 {
                            self.mailbox[id] = [0, 0];
                            self.mailbox_valid &= !(1 << id);
                        }
                    }
                }
                // RESET_TSC is bit 52; RESET_GPN/RESET_SPU bits are harmless
                // for our model.
                if value & (1 << 52) != 0 {
                    self.tsc = 0;
                }
                if value & (1 << 48) != 0 {
                    // RESET_SPU: clear structures and mailbox state.
                    for s in &mut self.structs {
                        s.clear();
                    }
                    self.mailbox_valid = 0;
                }
            }
            _ => {}
        }
    }
}
