use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};

pub const RING_WORDS: usize = 252; // MSG_DATA (0x7e0) / 8
pub const GPC_READY: u8 = 4;
pub const GPC_BUSY: u8 = 5;

pub struct HostState {
    pub state: u8,
    pub start_request: bool,
    pub config: u64,

    // Host -> GPC ring (as seen by the guest at MSG_MEMORY_BASE).
    pub h2c_ring: [u64; RING_WORDS],
    pub h2c_pidx: u64,
    pub h2c_cidx: u64,
    pub h2c_partial: Vec<u8>,

    // GPC -> Host byte stream.
    pub c2h_queue: VecDeque<u8>,

    // Reset/load handshake with the CPU thread.
    pub reset_generation: u64,
    pub reset_binary: Vec<u8>,
    pub reset_ack: u64,
    pub loaded: bool,
    pub stop: bool,
}

impl Default for HostState {
    fn default() -> Self {
        Self {
            state: 0,
            start_request: false,
            config: 0,
            h2c_ring: [0; RING_WORDS],
            h2c_pidx: 0,
            h2c_cidx: 0,
            h2c_partial: Vec::new(),
            c2h_queue: VecDeque::new(),
            reset_generation: 0,
            reset_binary: Vec::new(),
            reset_ack: 0,
            loaded: false,
            stop: false,
        }
    }
}

pub struct Shared {
    pub m: Mutex<HostState>,
    pub cv_ready: Condvar,
    pub cv_h2c: Condvar,
    pub cv_c2h: Condvar,
    pub cv_reset: Condvar,
}

impl Shared {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            m: Mutex::new(HostState::default()),
            cv_ready: Condvar::new(),
            cv_h2c: Condvar::new(),
            cv_c2h: Condvar::new(),
            cv_reset: Condvar::new(),
        })
    }
}
