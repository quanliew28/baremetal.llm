//! `bmllm.mode=membench`: memory bandwidth of the CPU cores, of the GPU and of
//! both at once, and what synchronising costs, as `bmprof` lines
//! (`gpu_offload::membench`, `docs/phase27/PROFILING.md`).

use alloc::format;
use alloc::string::{String, ToString};

use gpu_offload::membench::{self, Plan, Pool};
use gpu_runner::gpu::Runner;
use platform_alioth::gpu::start;
use platform_api::WorkerPool;

use crate::board::KernelPlatform;

fn now() -> u64 {
    crate::board::timer::now_ns()
}

fn measure(platform: &KernelPlatform) -> Result<(), String> {
    // Only a reset stops a GPU that failed, so a fatal error must cause one.
    let failsafe = platform
        .bootargs()
        .is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.failsafe=reset"));
    if !failsafe {
        return Err("the GPU needs bmllm.failsafe=reset".into());
    }
    let workers: &dyn WorkerPool = &platform.workers;
    let dispatch = |n: usize, f: &(dyn Fn(usize) + Sync)| workers.run(n, f);
    let pool = Pool {
        workers: workers.workers(),
        run: &dispatch,
    };
    let plan = Plan::default();
    let mut say = |line: core::fmt::Arguments<'_>| println!("BMLLM: {}", line);
    say(format_args!(
        "bmprof run system=metal backend=membench workers={}",
        pool.workers
    ));
    let mut guard = crate::thermal::begin(platform, "membench", 1, 0).ok_or("thermal refusal")?;
    let mut cool = || {
        if guard.check_now() {
            Ok(())
        } else {
            Err(String::from("thermal stop"))
        }
    };
    membench::cpu(&pool, &now, plan, &mut say)?;
    cool()?;
    membench::pool_rounds(&pool, &now, plan, &mut say);
    cool()?;
    let device = start::device()?;
    // The runner checks the GPU's own heat after every submission.
    let mut runner = Runner::new(device).map_err(|e| e.to_string())?;
    let done =
        membench::gpu(&mut runner, &pool, &now, plan, &mut say).map_err(|e| format!("gpu: {e}"));
    if runner.hung() {
        crate::gpu_mode::reset_hung();
    }
    let rested = runner.dev.rest().map_err(|e| e.to_string());
    crate::thermal::finish(&mut guard, "membench");
    done.and(rested)
}

/// Run and print the outcome.
pub fn run(platform: &mut KernelPlatform) -> bool {
    let done = measure(platform);
    match &done {
        Ok(()) => println!("BMLLM: MEMBENCH PASS"),
        Err(why) => println!("BMLLM: MEMBENCH FAIL: {}", why),
    }
    done.is_ok()
}
