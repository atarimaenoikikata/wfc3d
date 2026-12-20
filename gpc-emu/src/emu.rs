use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use risky_core::{Cpu64, StepOutcome, step};

use crate::cpu::{CpuBus, RAM_BASE};
use crate::handlers::parse_handlers_file;
use crate::shared::{GPC_BUSY, GPC_READY, RING_WORDS, Shared};

fn cpu_thread(shared: Arc<Shared>) {
    let mut cpu = Cpu64::new();
    let mut bus = CpuBus::new(shared.clone());
    let mut my_gen = 0u64;
    let mut trap_logged = 0u32;

    loop {
        let reset = {
            let mut st = shared.m.lock().unwrap();
            if st.stop {
                break;
            }
            if st.reset_generation != my_gen {
                my_gen = st.reset_generation;
                let bin = std::mem::take(&mut st.reset_binary);
                st.state = GPC_READY;
                st.start_request = false;
                st.config = 0;
                st.h2c_pidx = 0;
                st.h2c_cidx = 0;
                st.h2c_partial.clear();
                st.c2h_queue.clear();
                st.loaded = true;
                st.reset_ack = my_gen;
                shared.cv_reset.notify_all();
                shared.cv_ready.notify_all();
                Some(bin)
            } else if !st.loaded {
                st = shared.cv_reset.wait(st).unwrap();
                continue;
            } else {
                None
            }
        };

        if let Some(bin) = reset {
            bus.reset(&bin);
            cpu = Cpu64::new();
            cpu.pc = RAM_BASE;
            trap_logged = 0;
            continue;
        }

        match step(&mut cpu, &mut bus) {
            StepOutcome::Ok => {
                bus.tick();
            }
            StepOutcome::Trapped(t) => {
                if trap_logged < 10 {
                    eprintln!("gpc-emu: guest trap at pc=0x{:x}: {:?}", cpu.pc, t);
                }
                trap_logged = trap_logged.saturating_add(1);
                thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

pub struct Emulator {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    handlers: HashMap<String, u64>,
}

impl Emulator {
    pub fn new() -> Self {
        let shared = Shared::new();
        let thread = {
            let shared = shared.clone();
            thread::Builder::new()
                .name("gpc-cpu".into())
                .spawn(move || cpu_thread(shared))
                .expect("spawn cpu thread")
        };
        Self {
            shared,
            thread: Some(thread),
            handlers: HashMap::new(),
        }
    }

    pub fn def_handlers(&mut self, path: impl AsRef<Path>) -> std::io::Result<()> {
        self.handlers = parse_handlers_file(path.as_ref())?;
        Ok(())
    }

    pub fn handlers(&self) -> &HashMap<String, u64> {
        &self.handlers
    }

    pub fn handler_id(&self, name: &str) -> Option<u64> {
        self.handlers.get(name).copied()
    }

    pub fn load_swk(&self, bytes: &[u8]) -> Result<(), String> {
        let generation = {
            let mut st = self.shared.m.lock().unwrap();
            st.reset_generation += 1;
            st.reset_binary = bytes.to_vec();
            st.reset_ack = st.reset_generation.wrapping_sub(1);
            let generation = st.reset_generation;
            self.shared.cv_reset.notify_all();
            generation
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut st = self.shared.m.lock().unwrap();
        while st.reset_ack != generation {
            let now = Instant::now();
            if now >= deadline {
                return Err("timed out waiting for CPU reset".into());
            }
            let (guard, _) = self
                .shared
                .cv_reset
                .wait_timeout(st, deadline - now)
                .unwrap();
            st = guard;
        }
        Ok(())
    }

    pub fn load_swk_file(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let bytes = std::fs::read(path)?;
        self.load_swk(&bytes).map_err(std::io::Error::other)
    }

    pub fn wait_ready(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = self.shared.m.lock().unwrap();
        while st.state != GPC_READY {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (guard, _) = self
                .shared
                .cv_ready
                .wait_timeout(st, deadline - now)
                .unwrap();
            st = guard;
        }
        true
    }

    pub fn start(&self, handler_id: u64) -> Result<(), String> {
        if !self.wait_ready(Duration::from_secs(5)) {
            return Err("GPC did not become ready before start".into());
        }
        let mut st = self.shared.m.lock().unwrap();
        st.state = GPC_BUSY;
        st.config = handler_id;
        st.start_request = true;
        Ok(())
    }

    pub fn start_handler(&self, name: &str) -> Result<(), String> {
        let id = self
            .handler_id(name)
            .ok_or_else(|| format!("unknown handler: {name}"))?;
        self.start(id)
    }

    pub fn finish(&self) -> Result<(), String> {
        if self.wait_ready(Duration::from_secs(600)) {
            Ok(())
        } else {
            Err("timed out waiting for GPC ready".into())
        }
    }

    pub fn send_bytes(&self, data: &[u8]) {
        let mut st = self.shared.m.lock().unwrap();
        let mut idx = 0usize;
        while idx < data.len() {
            let need = 8 - st.h2c_partial.len();
            let take = need.min(data.len() - idx);
            st.h2c_partial.extend_from_slice(&data[idx..idx + take]);
            idx += take;
            if st.h2c_partial.len() == 8 {
                let mut word_bytes = [0u8; 8];
                word_bytes.copy_from_slice(&st.h2c_partial);
                let word = u64::from_le_bytes(word_bytes);
                st.h2c_partial.clear();
                loop {
                    let pidx = st.h2c_pidx as usize;
                    let next = (pidx + 1) % RING_WORDS;
                    if next != st.h2c_cidx as usize {
                        st.h2c_ring[pidx] = word;
                        st.h2c_pidx = next as u64;
                        break;
                    }
                    st = self.shared.cv_h2c.wait(st).unwrap();
                }
            }
        }
    }

    pub fn send_words(&self, words: &[u64]) {
        let mut bytes = Vec::with_capacity(words.len() * 8);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        self.send_bytes(&bytes);
    }

    pub fn send_word(&self, word: u64) {
        self.send_words(&[word]);
    }

    pub fn recv_bytes(&self, n: usize) -> Vec<u8> {
        let mut st = self.shared.m.lock().unwrap();
        while st.c2h_queue.len() < n {
            st = self.shared.cv_c2h.wait(st).unwrap();
        }
        st.c2h_queue.drain(..n).collect()
    }

    pub fn recv_words(&self, n: usize) -> Vec<u64> {
        let bytes = self.recv_bytes(n * 8);
        bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    pub fn recv_word(&self) -> u64 {
        self.recv_words(1)[0]
    }

    pub fn stop(&mut self) {
        {
            let mut st = self.shared.m.lock().unwrap();
            st.stop = true;
            self.shared.cv_reset.notify_all();
            self.shared.cv_ready.notify_all();
            self.shared.cv_h2c.notify_all();
            self.shared.cv_c2h.notify_all();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Default for Emulator {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Emulator {
    fn drop(&mut self) {
        self.stop();
    }
}
