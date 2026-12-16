use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

type Job = dyn Fn(usize, usize) + Sync;

#[repr(align(128))]
pub struct Padded<T>(pub T);

impl<T> std::ops::Deref for Padded<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

struct Shared {
    gate: Padded<AtomicU64>,
    current: Padded<AtomicPtr<()>>,
    sleepers: Padded<AtomicUsize>,
    lock: Mutex<()>,
    wake: Condvar,
    stop: AtomicBool,
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: usize,
    busy: Mutex<()>,
}

const EPOCH: u32 = 16;
const OPEN: u64 = 1 << 15;
const SPIN: Duration = Duration::from_micros(200);
const YIELD: Duration = Duration::from_millis(5);

struct JobBox {
    job: &'static Job,
}

impl Shared {
    fn epoch(&self, order: Ordering) -> u64 {
        self.gate.load(order) >> EPOCH
    }

    fn enter(&self, epoch: u64) -> bool {
        let mut gate = self.gate.load(Ordering::Acquire);
        while gate >> EPOCH == epoch && gate & OPEN != 0 {
            match self.gate.compare_exchange_weak(gate, gate + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return true,
                Err(now) => gate = now,
            }
        }
        false
    }

    fn leave(&self) {
        self.gate.fetch_sub(1, Ordering::AcqRel);
    }

    fn occupied(&self) -> bool {
        self.gate.load(Ordering::Acquire) & (OPEN - 1) != 0
    }
}

fn wait_while(waiting: impl Fn() -> bool) {
    let started = Instant::now();
    let mut spins = 0u32;
    while waiting() {
        spins = spins.wrapping_add(1);
        if spins % 128 == 0 && started.elapsed() > SPIN {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
}

fn wait_for_epoch(shared: &Shared, seen: u64) -> Option<u64> {
    let started = Instant::now();
    let mut spins = 0u32;
    loop {
        let epoch = shared.epoch(Ordering::Acquire);
        if epoch != seen {
            return Some(epoch);
        }
        if shared.stop.load(Ordering::Relaxed) {
            return None;
        }
        spins = spins.wrapping_add(1);
        if spins % 128 != 0 {
            std::hint::spin_loop();
            continue;
        }
        let elapsed = started.elapsed();
        if elapsed < SPIN {
            std::hint::spin_loop();
        } else if elapsed < YIELD {
            std::thread::yield_now();
        } else {
            let guard = shared.lock.lock().unwrap();
            shared.sleepers.fetch_add(1, Ordering::SeqCst);
            if shared.epoch(Ordering::SeqCst) == seen && !shared.stop.load(Ordering::Acquire) {
                let _unused = shared.wake.wait_timeout(guard, Duration::from_millis(200)).unwrap();
            }
            shared.sleepers.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

fn worker(shared: Arc<Shared>, index: usize, count: usize) {
    let mut seen = 0;
    while let Some(epoch) = wait_for_epoch(&shared, seen) {
        seen = epoch;
        if shared.enter(epoch) {
            let pointer = shared.current.load(Ordering::Acquire) as *const JobBox;
            let job = unsafe { (*pointer).job };
            job(index, count);
            shared.leave();
        }
    }
}

impl Pool {
    fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            gate: Padded(AtomicU64::new(0)),
            current: Padded(AtomicPtr::new(std::ptr::null_mut())),
            sleepers: Padded(AtomicUsize::new(0)),
            lock: Mutex::new(()),
            wake: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        let workers = threads.saturating_sub(1);
        for index in 0..workers {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name(format!("ivonar-{index}"))
                .spawn(move || worker(shared, index + 1, workers + 1))
                .expect("worker thread");
        }
        Self { shared, workers, busy: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.workers + 1
    }

    pub fn run<F: Fn(usize, usize) + Sync>(&self, job: F) {
        let finished = AtomicUsize::new(0);
        let counted = |index: usize, count: usize| {
            job(index, count);
            finished.fetch_add(1, Ordering::AcqRel);
        };
        self.region(&counted, || finished.load(Ordering::Acquire) <= self.workers);
    }

    fn region(&self, job: &(dyn Fn(usize, usize) + Sync + '_), unfinished: impl Fn() -> bool) {
        let count = self.workers + 1;
        if self.workers == 0 {
            job(0, 1);
            return;
        }
        let _guard = self.busy.lock().unwrap();
        let erased: &'static Job = unsafe { std::mem::transmute::<&(dyn Fn(usize, usize) + Sync + '_), &'static Job>(job) };
        let boxed = JobBox { job: erased };
        let shared = &self.shared;
        shared.current.store(&boxed as *const JobBox as *mut (), Ordering::Release);
        let epoch = shared.epoch(Ordering::Relaxed) + 1;
        shared.gate.store(epoch << EPOCH | OPEN, Ordering::SeqCst);
        if shared.sleepers.load(Ordering::SeqCst) > 0 {
            let _lock = shared.lock.lock().unwrap();
            shared.wake.notify_all();
        }
        job(0, count);
        wait_while(unfinished);
        shared.gate.fetch_and(!OPEN, Ordering::AcqRel);
        wait_while(|| shared.occupied());
    }

    pub fn split(total: usize, index: usize, count: usize) -> std::ops::Range<usize> {
        let base = total / count;
        let extra = total % count;
        let start = index * base + index.min(extra);
        let end = start + base + usize::from(index < extra);
        start..end
    }

    pub fn steal<F: Fn(usize) + Sync>(&self, total: usize, body: F) {
        if total == 0 {
            return;
        }
        let count = self.threads().min(total);
        if count == 1 {
            for item in 0..total {
                body(item);
            }
            return;
        }
        let cursors: Vec<Padded<AtomicUsize>> = (0..count).map(|index| Padded(AtomicUsize::new(Pool::split(total, index, count).start))).collect();
        let share = |index: usize, _: usize| {
            if index >= count {
                return;
            }
            for offset in 0..count {
                let victim = (index + offset) % count;
                let end = Pool::split(total, victim, count).end;
                let cursor = &cursors[victim];
                if cursor.load(Ordering::Relaxed) >= end {
                    continue;
                }
                loop {
                    let item = cursor.fetch_add(1, Ordering::Relaxed);
                    if item >= end {
                        break;
                    }
                    body(item);
                }
            }
        };
        self.region(&share, || false);
    }
}

#[cfg(target_os = "windows")]
fn physical_cores() -> Option<usize> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: i32, buffer: *mut u8, length: *mut u32) -> i32;
    }
    let mut length = 0u32;
    unsafe { GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut length) };
    if length == 0 {
        return None;
    }
    let mut buffer = vec![0u64; (length as usize).div_ceil(8)];
    if unsafe { GetLogicalProcessorInformationEx(0, buffer.as_mut_ptr() as *mut u8, &mut length) } == 0 {
        return None;
    }
    let bytes = unsafe { std::slice::from_raw_parts(buffer.as_ptr() as *const u8, length as usize) };
    let mut classes = Vec::new();
    let mut offset = 0usize;
    while offset + 10 <= bytes.len() {
        let relationship = u32::from_le_bytes(bytes[offset..offset + 4].try_into().ok()?);
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().ok()?) as usize;
        if size == 0 {
            break;
        }
        if relationship == 0 {
            classes.push(bytes[offset + 9]);
        }
        offset += size;
    }
    performance_cores(&classes)
}

#[cfg(target_os = "windows")]
fn performance_cores(classes: &[u8]) -> Option<usize> {
    let best = *classes.iter().max()?;
    let fast = classes.iter().filter(|class| **class == best).count();
    Some(if fast < 4 || fast * 2 < classes.len() { classes.len() } else { fast })
}

#[cfg(target_os = "linux")]
fn cpu_list(text: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',') {
        let mut ends = part.split('-');
        let first = ends.next().and_then(|v| v.trim().parse::<usize>().ok());
        let last = ends.next().and_then(|v| v.trim().parse::<usize>().ok());
        match (first, last) {
            (Some(a), Some(b)) if a <= b => cpus.extend(a..=b),
            (Some(a), None) => cpus.push(a),
            _ => {}
        }
    }
    cpus
}

#[cfg(target_os = "linux")]
fn physical_cores() -> Option<usize> {
    use std::collections::HashSet;
    let read = |path: String| std::fs::read_to_string(path).ok();
    let online = read("/sys/devices/system/cpu/online".into()).map(|t| cpu_list(&t)).unwrap_or_default();
    let performance = read("/sys/devices/cpu_core/cpus".into()).map(|t| cpu_list(&t)).filter(|cpus| cpus.len() >= 8 && (online.is_empty() || cpus.len() * 2 >= online.len()));
    let candidates: Vec<usize> = match &performance {
        Some(cpus) => cpus.iter().copied().filter(|cpu| online.is_empty() || online.contains(cpu)).collect(),
        None => online,
    };
    let mut cores = HashSet::new();
    for cpu in &candidates {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
        let core = read(format!("{base}/core_id")).and_then(|v| v.trim().parse::<i64>().ok());
        let package = read(format!("{base}/physical_package_id")).and_then(|v| v.trim().parse::<i64>().ok()).unwrap_or(0);
        match core {
            Some(core) => {
                cores.insert((package, core));
            }
            None => {
                cores.clear();
                break;
            }
        }
    }
    if !cores.is_empty() {
        return Some(cores.len());
    }
    let info = read("/proc/cpuinfo".into())?;
    let mut package = 0i64;
    for line in info.lines() {
        let mut parts = line.splitn(2, ':');
        let key = parts.next().unwrap_or("").trim();
        let value = parts.next().unwrap_or("").trim();
        if key == "physical id" {
            package = value.parse().unwrap_or(0);
        } else if key == "core id" {
            if let Ok(core) = value.parse::<i64>() {
                cores.insert((package, core));
            }
        }
    }
    if cores.is_empty() {
        None
    } else {
        Some(cores.len())
    }
}

#[cfg(target_os = "macos")]
fn physical_cores() -> Option<usize> {
    extern "C" {
        fn sysctlbyname(name: *const std::ffi::c_char, value: *mut std::ffi::c_void, length: *mut usize, new_value: *mut std::ffi::c_void, new_length: usize) -> i32;
    }
    let query = |name: &[u8]| -> Option<usize> {
        let mut value = 0i32;
        let mut length = std::mem::size_of::<i32>();
        let status = unsafe { sysctlbyname(name.as_ptr() as *const std::ffi::c_char, &mut value as *mut i32 as *mut std::ffi::c_void, &mut length, std::ptr::null_mut(), 0) };
        if status == 0 && value > 0 {
            Some(value as usize)
        } else {
            None
        }
    };
    let all = query(b"hw.physicalcpu\0");
    match (query(b"hw.perflevel0.physicalcpu\0"), all) {
        (Some(fast), Some(all)) if fast >= 4 && fast * 2 >= all => Some(fast),
        (Some(fast), None) => Some(fast),
        (_, all) => all,
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
fn physical_cores() -> Option<usize> {
    None
}

pub fn default_threads() -> usize {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    physical_cores().filter(|cores| *cores > 0).map(|cores| cores.min(logical)).unwrap_or(logical).max(1)
}

static POOL: OnceLock<Pool> = OnceLock::new();

pub fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        let threads = std::env::var("IVONAR_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| *n > 0)
            .unwrap_or_else(default_threads);
        Pool::new(threads.max(1))
    })
}

pub struct SendPtr<T>(pub *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    pub fn new(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr())
    }

    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(start), len)
    }
}

pub fn parallel_for<F: Fn(usize) + Sync>(total: usize, body: F) {
    if total == 0 {
        return;
    }
    if total == 1 {
        body(0);
        return;
    }
    pool().steal(total, body);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steal_visits_every_item_once() {
        for total in [1usize, 2, 3, 7, 64, 1000] {
            let hits: Vec<AtomicUsize> = (0..total).map(|_| AtomicUsize::new(0)).collect();
            pool().steal(total, |item| {
                hits[item].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "total {total}");
        }
    }

    #[test]
    fn every_thread_of_a_run_takes_part_exactly_once() {
        let pool = Pool::new(4);
        for _ in 0..2_000 {
            let hits: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
            pool.run(|index, count| {
                assert_eq!(count, 4);
                hits[index].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
            let sum = AtomicUsize::new(0);
            pool.steal(9, |item| {
                sum.fetch_add(item + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 45);
        }
    }

    #[test]
    fn a_region_does_not_wait_for_threads_that_never_came() {
        let pool = Pool::new(3);
        let gate = &pool.shared.gate;
        pool.steal(64, |_| std::hint::spin_loop());
        assert_eq!(gate.load(Ordering::Acquire) & (2 * OPEN - 1), 0);
        let epoch = pool.shared.epoch(Ordering::Acquire);
        assert!(!pool.shared.enter(epoch) && !pool.shared.enter(epoch + 1));
    }

    #[test]
    fn default_threads_is_within_logical_count() {
        let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let threads = default_threads();
        assert!(threads >= 1 && threads <= logical);
    }

    #[test]
    fn split_covers_range() {
        for total in 0..50usize {
            for count in 1..9usize {
                let mut next = 0;
                for index in 0..count {
                    let range = Pool::split(total, index, count);
                    assert_eq!(range.start, next);
                    next = range.end;
                }
                assert_eq!(next, total);
            }
        }
    }
}
