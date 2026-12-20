use std::cell::RefCell;
use std::sync::Arc;
use std::time::Duration;

use risky_core::{GuestMemory, MemFault};

use crate::lnh::Lnh;
use crate::shared::{GPC_READY, RING_WORDS, Shared};

pub const RAM_BASE: u64 = 0x100_000;
pub const RAM_SIZE: usize = 64 * 1024;
pub const AXI_BASE: u64 = 0x200_000;
pub const MSG_BASE: u64 = 0x201_000;
pub const BIN_BASE: u64 = 0x210_000;
pub const LNH_BASE: u64 = 0x300_000;
pub const C2H_BASE: u64 = 0x400_000;

pub const MSG_DATA: u64 = 0x7e0;
pub const MSG_PIDX: u64 = MSG_DATA;
pub const MSG_CIDX: u64 = MSG_DATA + 8;

struct Local {
    ram: Vec<u8>,
    bin_ram: Vec<u8>,
    lnh: Lnh,
}

pub struct CpuBus {
    shared: Arc<Shared>,
    local: RefCell<Local>,
}

impl CpuBus {
    pub fn new(shared: Arc<Shared>) -> Self {
        Self {
            shared,
            local: RefCell::new(Local {
                ram: vec![0; RAM_SIZE],
                bin_ram: vec![0; RAM_SIZE],
                lnh: Lnh::new(),
            }),
        }
    }

    pub fn reset(&mut self, binary: &[u8]) {
        let local = self.local.get_mut();
        local.ram.fill(0);
        local.bin_ram.fill(0);
        local.lnh = Lnh::new();
        let n = binary.len().min(RAM_SIZE);
        local.ram[..n].copy_from_slice(&binary[..n]);
    }

    pub fn tick(&self) {
        self.local.borrow_mut().lnh.tick();
    }

    fn fault(addr: u64, len: u64) -> MemFault {
        MemFault::OutOfBounds { addr, len }
    }

    fn ram_read(&self, addr: u64, len: usize) -> Option<u64> {
        let local = self.local.borrow();
        let base = if (RAM_BASE..RAM_BASE + RAM_SIZE as u64).contains(&addr) {
            (addr - RAM_BASE) as usize
        } else if (BIN_BASE..BIN_BASE + RAM_SIZE as u64).contains(&addr) {
            return Self::read_slice(&local.bin_ram, (addr - BIN_BASE) as usize, len);
        } else {
            return None;
        };
        Self::read_slice(&local.ram, base, len)
    }

    fn read_slice(slice: &[u8], off: usize, len: usize) -> Option<u64> {
        if off.checked_add(len)? > slice.len() {
            return None;
        }
        let mut v = 0u64;
        for i in 0..len {
            v |= (slice[off + i] as u64) << (8 * i);
        }
        Some(v)
    }

    fn ram_write(&self, addr: u64, len: usize, value: u64) -> bool {
        let mut local = self.local.borrow_mut();
        let (slice, off) = if (RAM_BASE..RAM_BASE + RAM_SIZE as u64).contains(&addr) {
            (&mut local.ram, (addr - RAM_BASE) as usize)
        } else if (BIN_BASE..BIN_BASE + RAM_SIZE as u64).contains(&addr) {
            (&mut local.bin_ram, (addr - BIN_BASE) as usize)
        } else {
            return false;
        };
        if off + len > slice.len() {
            return false;
        }
        for i in 0..len {
            slice[off + i] = (value >> (8 * i)) as u8;
        }
        true
    }

    fn read_val(&self, addr: u64, len: usize) -> Result<u64, MemFault> {
        if (RAM_BASE..RAM_BASE + RAM_SIZE as u64).contains(&addr)
            || (BIN_BASE..BIN_BASE + RAM_SIZE as u64).contains(&addr)
        {
            return self
                .ram_read(addr, len)
                .ok_or_else(|| Self::fault(addr, len as u64));
        }
        if (AXI_BASE..AXI_BASE + 0x1000).contains(&addr) {
            return self.control_read(addr, len);
        }
        if (MSG_BASE..MSG_BASE + 0x1000).contains(&addr) {
            return self.msg_read(addr, len);
        }
        if (LNH_BASE..LNH_BASE + 0x200).contains(&addr) {
            if len != 8 || (addr & 7) != 0 {
                // The LNH register interface is 64-bit only in practice.
                let mut v = 0u64;
                for i in 0..len {
                    let b = self.lnh_read64(addr + i as u64 - (addr & 7));
                    v |= ((b >> (8 * ((addr & 7) as usize + i))) & 0xff) << (8 * i);
                }
                return Ok(v);
            }
            return Ok(self.lnh_read64(addr));
        }
        if (C2H_BASE..C2H_BASE + 0x10).contains(&addr) {
            return Ok(0);
        }
        Err(Self::fault(addr, len as u64))
    }

    fn write_val(&mut self, addr: u64, len: usize, value: u64) -> Result<(), MemFault> {
        if (RAM_BASE..RAM_BASE + RAM_SIZE as u64).contains(&addr)
            || (BIN_BASE..BIN_BASE + RAM_SIZE as u64).contains(&addr)
        {
            if self.ram_write(addr, len, value) {
                return Ok(());
            }
            return Err(Self::fault(addr, len as u64));
        }
        if (AXI_BASE..AXI_BASE + 0x1000).contains(&addr) {
            return self.control_write(addr, len, value);
        }
        if (MSG_BASE..MSG_BASE + 0x1000).contains(&addr) {
            return self.msg_write(addr, len, value);
        }
        if (LNH_BASE..LNH_BASE + 0x200).contains(&addr) {
            if len == 8 && (addr & 7) == 0 {
                self.lnh_write64(addr, value);
                return Ok(());
            }
            return Err(Self::fault(addr, len as u64));
        }
        if (C2H_BASE..C2H_BASE + 0x10).contains(&addr) {
            if len == 8 && addr == C2H_BASE {
                self.c2h_push(value);
                return Ok(());
            }
            if addr == C2H_BASE + 8 {
                // C2H_FLUSH: data is already delivered immediately.
                self.shared.cv_c2h.notify_all();
                return Ok(());
            }
            return Err(Self::fault(addr, len as u64));
        }
        Err(Self::fault(addr, len as u64))
    }

    fn control_read(&self, addr: u64, len: usize) -> Result<u64, MemFault> {
        let off = addr - AXI_BASE;
        if len == 8 {
            let mut st = self.shared.m.lock().unwrap();
            let v = match off {
                0x00 => (st.start_request as u64) & 1,
                0x08 => st.state as u64,
                0x10 => {
                    let v = st.config;
                    st.start_request = false;
                    v
                }
                0x18 => 0,
                _ => 0,
            };
            return Ok(v);
        }
        if len == 1 {
            if off == 0 {
                let started = {
                    let st = self.shared.m.lock().unwrap();
                    st.start_request
                };
                if !started {
                    std::thread::sleep(Duration::from_micros(50));
                }
                return Ok(started as u64);
            }
            if off == 8 {
                let st = self.shared.m.lock().unwrap();
                return Ok(st.state as u64);
            }
            if off == 0x10 {
                let mut st = self.shared.m.lock().unwrap();
                let v = st.config as u8;
                st.start_request = false;
                return Ok(v as u64);
            }
            return Ok(0);
        }
        // Fall back to byte composition for unusual widths.
        let mut v = 0u64;
        for i in 0..len {
            let b = self.control_read(addr + i as u64, 1)? as u8;
            v |= (b as u64) << (8 * i);
        }
        Ok(v)
    }

    fn control_write(&mut self, addr: u64, len: usize, value: u64) -> Result<(), MemFault> {
        let off = addr - AXI_BASE;
        if len == 1 && off == 8 {
            let mut st = self.shared.m.lock().unwrap();
            st.state = value as u8;
            if st.state == GPC_READY {
                self.shared.cv_ready.notify_all();
            }
            return Ok(());
        }
        if len == 8 && off == 0x18 {
            return Ok(());
        }
        if len == 8 && off == 8 {
            let mut st = self.shared.m.lock().unwrap();
            st.state = value as u8;
            if st.state == GPC_READY {
                self.shared.cv_ready.notify_all();
            }
            return Ok(());
        }
        // Ignore other control writes.
        Ok(())
    }

    fn msg_read(&self, addr: u64, len: usize) -> Result<u64, MemFault> {
        if len != 8 {
            let mut v = 0u64;
            for i in 0..len {
                let b = self.msg_read(addr + i as u64, 8)? >> (8 * ((addr & 7) as usize + i));
                v |= (b & 0xff) << (8 * i);
            }
            return Ok(v);
        }
        let off = addr - MSG_BASE;
        if off < MSG_DATA {
            let idx = (off / 8) as usize;
            let st = self.shared.m.lock().unwrap();
            return Ok(st.h2c_ring[idx]);
        }
        match off {
            MSG_PIDX => {
                let (pidx, cidx) = {
                    let st = self.shared.m.lock().unwrap();
                    (st.h2c_pidx, st.h2c_cidx)
                };
                if pidx == cidx {
                    std::thread::sleep(Duration::from_micros(50));
                }
                Ok(pidx)
            }
            MSG_CIDX => {
                let st = self.shared.m.lock().unwrap();
                Ok(st.h2c_cidx)
            }
            _ => Ok(0),
        }
    }

    fn msg_write(&mut self, addr: u64, len: usize, value: u64) -> Result<(), MemFault> {
        let off = addr - MSG_BASE;
        if len == 8 && off == MSG_CIDX {
            let mut st = self.shared.m.lock().unwrap();
            st.h2c_cidx = value % RING_WORDS as u64;
            self.shared.cv_h2c.notify_all();
            return Ok(());
        }
        // Writes to other MSG offsets are ignored.
        Ok(())
    }

    fn lnh_read64(&self, addr: u64) -> u64 {
        let offset = addr - LNH_BASE;
        let mut local = self.local.borrow_mut();
        local.lnh.read_reg(offset)
    }

    fn lnh_write64(&self, addr: u64, value: u64) {
        let offset = addr - LNH_BASE;
        let mut local = self.local.borrow_mut();
        local.lnh.write_reg(offset, value);
    }

    fn c2h_push(&self, word: u64) {
        let mut st = self.shared.m.lock().unwrap();
        for b in word.to_le_bytes() { st.c2h_queue.push_back(b); }
        self.shared.cv_c2h.notify_all();
    }
}

impl GuestMemory for CpuBus {
    fn read_u8(&self, addr: u64) -> Result<u8, MemFault> {
        self.read_val(addr, 1).map(|v| v as u8)
    }

    fn read_u16(&self, addr: u64) -> Result<u16, MemFault> {
        self.read_val(addr, 2).map(|v| v as u16)
    }

    fn read_u32(&self, addr: u64) -> Result<u32, MemFault> {
        self.read_val(addr, 4).map(|v| v as u32)
    }

    fn read_u64(&self, addr: u64) -> Result<u64, MemFault> {
        self.read_val(addr, 8)
    }

    fn write_u8(&mut self, addr: u64, val: u8) -> Result<(), MemFault> {
        self.write_val(addr, 1, val as u64)
    }

    fn write_u16(&mut self, addr: u64, val: u16) -> Result<(), MemFault> {
        self.write_val(addr, 2, val as u64)
    }

    fn write_u32(&mut self, addr: u64, val: u32) -> Result<(), MemFault> {
        self.write_val(addr, 4, val as u64)
    }

    fn write_u64(&mut self, addr: u64, val: u64) -> Result<(), MemFault> {
        self.write_val(addr, 8, val)
    }

    fn fetch_u16(&self, addr: u64) -> Result<u16, MemFault> {
        self.read_val(addr, 2).map(|v| v as u16)
    }

    fn fetch_u32(&self, addr: u64) -> Result<u32, MemFault> {
        self.read_val(addr, 4).map(|v| v as u32)
    }
}
