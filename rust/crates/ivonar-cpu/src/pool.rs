use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

type Job = dyn Fn(usize, usize) + Sync;

struct Shared {
    epoch: AtomicUsize,
    remaining: AtomicUsize,
    current: std::sync::atomic::AtomicPtr<()>,
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    wake: Condvar,
    stop: AtomicBool,
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: usize,
    busy: Mutex<()>,
}

const SPIN: Duration = Duration::from_millis(5);

struct JobBox {
    job: &'static Job,
}

fn worker(shared: Arc<Shared>, index: usize, count: usize) {
    let mut seen = 0usize;
    loop {
        let started = Instant::now();
        let mut spins = 0u32;
        loop {
            if shared.stop.load(Ordering::Acquire) {
                return;
            }
            let epoch = shared.epoch.load(Ordering::Acquire);
            if epoch != seen {
                seen = epoch;
                break;
            }
            spins = spins.wrapping_add(1);
            if spins % 64 == 0 && started.elapsed() > SPIN {
                let guard = shared.lock.lock().unwrap();
                shared.sleepers.fetch_add(1, Ordering::SeqCst);
                if shared.epoch.load(Ordering::SeqCst) == seen && !shared.stop.load(Ordering::Acquire) {
                    let _unused = shared.wake.wait_timeout(guard, Duration::from_millis(200)).unwrap();
                }
                shared.sleepers.fetch_sub(1, Ordering::AcqRel);
            } else {
                std::hint::spin_loop();
            }
        }
        let pointer = shared.current.load(Ordering::Acquire) as *const JobBox;
        let job = unsafe { (*pointer).job };
        job(index, count);
        shared.remaining.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Pool {
    fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            epoch: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            current: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            sleepers: AtomicUsize::new(0),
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
        let count = self.workers + 1;
        if self.workers == 0 {
            job(0, 1);
            return;
        }
        let _guard = self.busy.lock().unwrap();
        let reference: &(dyn Fn(usize, usize) + Sync + '_) = &job;
        let erased: &'static Job = unsafe {
            std::mem::transmute::<&(dyn Fn(usize, usize) + Sync + '_), &'static Job>(reference)
        };
        let boxed = JobBox { job: erased };
        let shared = &self.shared;
        shared.current.store(&boxed as *const JobBox as *mut (), Ordering::Release);
        shared.remaining.store(self.workers, Ordering::Release);
        shared.epoch.fetch_add(1, Ordering::SeqCst);
        if shared.sleepers.load(Ordering::SeqCst) > 0 {
            let _lock = shared.lock.lock().unwrap();
            shared.wake.notify_all();
        }
        job(0, count);
        while shared.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }

    pub fn split(total: usize, index: usize, count: usize) -> std::ops::Range<usize> {
        let base = total / count;
        let extra = total % count;
        let start = index * base + index.min(extra);
        let end = start + base + usize::from(index < extra);
        start..end
    }
}

static POOL: OnceLock<Pool> = OnceLock::new();

pub fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        let threads = std::env::var("IVONAR_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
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
    pool().run(|index, count| {
        for item in Pool::split(total, index, count) {
            body(item);
        }
    });
}
