//! A pool whose size changes between runs: every task runs once, the count
//! reported follows the limit, and no change of it can hang a run.

use platform_api::{WorkerPool, WorkerStat};
use platform_hosted::ThreadPool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn round(pool: &ThreadPool, tasks: usize) {
    let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
    pool.run(tasks, &|i| {
        hits[i].fetch_add(1, Ordering::Relaxed);
    });
    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
}

#[test]
fn every_task_runs_once_while_the_limit_changes() {
    let pool = ThreadPool::new(8);
    // No spin, a short one and the default: workers are caught asleep, on the
    // way to sleep, and polling.
    for spin_us in [0, 5, 500] {
        pool.set_worker_spin(Duration::from_micros(spin_us));
        let mut x = 1u64;
        for i in 0..3000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let active = 1 + (x % 8) as usize;
            pool.set_active_workers(active);
            assert_eq!(pool.workers(), active);
            round(&pool, 1 + (x >> 8) as usize % 40);
            if i % 500 == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

#[test]
fn a_worker_above_the_limit_takes_no_task() {
    let pool = ThreadPool::new(4);
    pool.set_active_workers(2);
    pool.reset_worker_stats();
    for _ in 0..200 {
        pool.run(16, &|_| std::thread::sleep(Duration::from_micros(1)));
    }
    let mut stats = [WorkerStat::default(); 4];
    assert_eq!(pool.worker_stats(&mut stats), 4);
    assert_eq!(stats[2].tasks + stats[3].tasks, 0, "{stats:?}");
    assert_eq!(stats[0].tasks + stats[1].tasks, 200 * 16);
    pool.set_active_workers(100);
    assert_eq!(pool.workers(), 4);
    pool.set_active_workers(0);
    assert_eq!(pool.workers(), 1);
    round(&pool, 10);
}

#[test]
fn a_pool_with_sleeping_spare_workers_can_be_dropped() {
    for _ in 0..200 {
        let pool = ThreadPool::new(6);
        round(&pool, 12);
        pool.set_active_workers(1);
        drop(pool);
    }
}
