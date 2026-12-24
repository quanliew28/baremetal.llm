//! `--affinity fast`: run on the fast cores only, on Linux and Android.
//!
//! Which cores are fast follows `backends/cpu/src/affinity.rs` of
//! OpenUnifiedNPU (Apache-2.0, commit 61597cda): by `cpuinfo_max_freq`, whole
//! frequency tiers within 25 % of the fastest (cores 4 to 7 on the SM8250).
//! The calling thread's mask is set once, before the worker pool starts, so the
//! workers inherit it. `sched_setaffinity` on one's own thread needs no
//! privilege.

/// `--affinity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Affinity {
    /// Wherever the scheduler puts the threads.
    None,
    Fast,
    /// The fast cores where [`auto_cores`] finds them, else as `None`.
    Auto,
}

/// What `auto` pins to: the fast cores, when cpufreq shows slower ones too,
/// the process may use every fast one, and they are at least as many as the
/// `workers` asked for.
pub fn auto_cores(
    frequencies: &[(u32, u64)],
    allowed: &[u32],
    workers: Option<usize>,
) -> Option<Vec<u32>> {
    let fast = fast_cores(frequencies);
    (fast.len() >= 2
        && fast.len() < frequencies.len()
        && fast.iter().all(|c| allowed.contains(c))
        && workers.is_none_or(|w| w <= fast.len()))
    .then_some(fast)
}

/// The fast cores among `(core, max kHz)`, ascending.
pub fn fast_cores(frequencies: &[(u32, u64)]) -> Vec<u32> {
    let max = frequencies.iter().map(|f| f.1).max().unwrap_or(0);
    let mut cores: Vec<u32> = frequencies
        .iter()
        .filter(|f| f.1.saturating_mul(4) >= max.saturating_mul(3))
        .map(|f| f.0)
        .collect();
    cores.sort_unstable();
    cores
}

fn frequencies() -> Vec<(u32, u64)> {
    (0..1024)
        .map_while(|core| {
            let path = format!("/sys/devices/system/cpu/cpu{core}/cpufreq/cpuinfo_max_freq");
            let text = std::fs::read_to_string(path).ok()?;
            Some((core, text.trim().parse().ok()?))
        })
        .collect()
}

/// One CPU as sysfs describes it; 0 where it does not say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cpu {
    pub id: u32,
    /// `cpu_capacity`: the scheduler's measure of the core, 1024 the largest.
    pub capacity: u32,
    pub max_khz: u64,
}

/// The CPUs of this system; empty where sysfs has none.
pub fn topology() -> Vec<Cpu> {
    let read = |core: u32, file: &str| -> Option<u64> {
        let path = format!("/sys/devices/system/cpu/cpu{core}/{file}");
        std::fs::read_to_string(path).ok()?.trim().parse().ok()
    };
    (0..1024)
        .take_while(|core| {
            std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{core}")).exists()
        })
        .map(|id| Cpu {
            id,
            capacity: read(id, "cpu_capacity").map_or(0, |c| c.min(u64::from(u32::MAX)) as u32),
            max_khz: read(id, "cpufreq/cpuinfo_max_freq").unwrap_or(0),
        })
        .collect()
}

/// Fastest first: capacity, then clock, then number.
pub fn ranked(cpus: &[Cpu]) -> Vec<u32> {
    let mut sorted = cpus.to_vec();
    sorted.sort_by_key(|c| (std::cmp::Reverse((c.capacity, c.max_khz)), c.id));
    sorted.iter().map(|c| c.id).collect()
}

/// `--cpus` against a topology, fastest first: `auto` (the fast tiers of
/// [`fast_cores`]), `all`, `topN`, or a list such as `4-7,0`.
pub fn select(cpus: &[Cpu], spec: &str) -> Result<Vec<u32>, String> {
    let order = ranked(cpus);
    if order.is_empty() {
        return Err("--cpus: this system does not list its CPUs".into());
    }
    let bad = || format!("invalid --cpus: {spec} (auto|all|topN|list such as 4-7,0)");
    let chosen: Vec<u32> = match spec {
        "all" => order.clone(),
        "auto" => {
            let clocks: Vec<(u32, u64)> = cpus.iter().map(|c| (c.id, c.max_khz)).collect();
            let fast = fast_cores(&clocks);
            order.iter().copied().filter(|c| fast.contains(c)).collect()
        }
        _ => {
            if let Some(n) = spec.strip_prefix("top") {
                let n: usize = n.parse().map_err(|_| bad())?;
                if n == 0 || n > order.len() {
                    return Err(format!("--cpus {spec}: there are {} CPUs", order.len()));
                }
                order[..n].to_vec()
            } else {
                let strict = spec.split(',').all(|part| {
                    let (a, b) = part.split_once('-').unwrap_or((part, part));
                    matches!((a.parse::<u32>(), b.parse::<u32>()), (Ok(a), Ok(b)) if a <= b)
                });
                let list = core_list(spec);
                if !strict || list.is_empty() {
                    return Err(bad());
                }
                if let Some(c) = list.iter().find(|c| !order.contains(c)) {
                    return Err(format!("--cpus: there is no CPU {c}"));
                }
                order.iter().copied().filter(|c| list.contains(c)).collect()
            }
        }
    };
    if chosen.is_empty() {
        return Err(bad());
    }
    Ok(chosen)
}

/// Bind the calling thread to `cpu`, saying so on stderr when it cannot.
pub(crate) fn pin_thread(cpu: u32) {
    if let Err(e) = set_mask(&[cpu]) {
        eprintln!("affinity: thread not bound to CPU {cpu}: {e}");
    }
}

/// The worker count without `--workers`: one per fast core where `auto` would
/// bind to them (Android), else one per logical CPU.
pub fn usual_workers() -> usize {
    cfg!(target_os = "android")
        .then(|| auto_cores(&frequencies(), &allowed(), None))
        .flatten()
        .map_or_else(crate::default_workers, |c| c.len())
}

/// Restrict this thread to the fast cores and say which. Fails, changing
/// nothing, where they are unknown, fewer than two, or not allowed.
pub fn pin_fast() -> Result<Vec<u32>, String> {
    let cores = fast_cores(&frequencies());
    if cores.len() < 2 {
        return Err("the fast cores are unknown".into());
    }
    set_mask(&cores)?;
    Ok(cores)
}

/// [`pin_fast`] if [`auto_cores`] says so; `None`: nothing was changed.
pub fn pin_auto(workers: Option<usize>) -> Option<Vec<u32>> {
    let cores = auto_cores(&frequencies(), &allowed(), workers)?;
    set_mask(&cores).ok()?;
    Some(cores)
}

/// The cores this thread may run on now (`Cpus_allowed_list`).
fn allowed() -> Vec<u32> {
    std::fs::read_to_string("/proc/thread-self/status")
        .ok()
        .and_then(|s| {
            let list = s
                .lines()
                .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?;
            Some(core_list(list.trim()))
        })
        .unwrap_or_default()
}

/// `0-3,6` to the cores; a part that does not parse is left out.
pub fn core_list(list: &str) -> Vec<u32> {
    list.split(',')
        .filter_map(|part| {
            let (first, last) = part.split_once('-').unwrap_or((part, part));
            Some(first.parse::<u32>().ok()?..=last.parse::<u32>().ok()?)
        })
        .flatten()
        .filter(|&c| c < 1024)
        .collect()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn set_mask(cores: &[u32]) -> Result<(), String> {
    /// 1024 cores, aligned as the kernel's `unsigned long` mask.
    #[repr(C, align(8))]
    struct CpuSet([u8; 128]);
    extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const CpuSet) -> i32;
    }
    let mut mask = CpuSet([0; 128]);
    for &core in cores {
        *mask
            .0
            .get_mut(core as usize / 8)
            .ok_or("core out of range")? |= 1 << (core % 8);
    }
    // SAFETY: the bionic and glibc declaration; `mask` is live and its size is
    // passed, the call only reads it, and pid 0 is this thread.
    if unsafe { sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &mask) } < 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn set_mask(_cores: &[u32]) -> Result<(), String> {
    Err("affinity is not supported on this system".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_tiers_of_known_chips_are_chosen() {
        let sm8250: Vec<(u32, u64)> = [1_804_800; 4]
            .into_iter()
            .chain([2_419_200, 2_419_200, 2_419_200, 3_187_200])
            .zip(0..)
            .map(|(f, c)| (c, f))
            .collect();
        assert_eq!(fast_cores(&sm8250), [4, 5, 6, 7]);
        assert_eq!(fast_cores(&[(0, 100), (1, 100)]), [0, 1]);
        assert!(fast_cores(&[]).is_empty());
    }

    #[test]
    fn cpus_are_ranked_and_selected_from_the_topology() {
        // Numbered so that the fast cores are not the last ones.
        let t: Vec<Cpu> = [(1024, 30), (400, 18), (870, 24), (870, 24), (400, 18)]
            .into_iter()
            .zip(0..)
            .map(|((capacity, max_khz), id)| Cpu {
                id,
                capacity,
                max_khz,
            })
            .collect();
        assert_eq!(ranked(&t), [0, 2, 3, 1, 4]);
        assert_eq!(select(&t, "top3").unwrap(), [0, 2, 3]);
        assert_eq!(select(&t, "auto").unwrap(), [0, 2, 3]);
        assert_eq!(select(&t, "all").unwrap(), [0, 2, 3, 1, 4]);
        assert_eq!(select(&t, "4,1-2").unwrap(), [2, 1, 4]);
        for bad in ["", "top0", "top6", "5", "2-1", "1,x", "topx"] {
            assert!(select(&t, bad).is_err(), "{bad}");
        }
        assert!(select(&[], "all").is_err());
    }

    #[test]
    fn auto_pins_only_where_it_can_help_and_may() {
        let sm8250: Vec<(u32, u64)> = [1_804_800; 4]
            .into_iter()
            .chain([2_419_200, 2_419_200, 2_419_200, 3_187_200])
            .zip(0..)
            .map(|(f, c)| (c, f))
            .collect();
        let all = core_list("0-7");
        let fast = Some(vec![4, 5, 6, 7]);
        assert_eq!(auto_cores(&sm8250, &all, None), fast);
        assert_eq!(auto_cores(&sm8250, &all, Some(3)), fast);
        // More workers than fast cores were asked for.
        assert_eq!(auto_cores(&sm8250, &all, Some(8)), None);
        // `taskset 0f`, or a part of the fast cores only.
        assert_eq!(auto_cores(&sm8250, &core_list("0-3"), None), None);
        assert_eq!(auto_cores(&sm8250, &core_list("0-5,7"), None), None);
        // One cluster, and unknown frequencies.
        assert_eq!(auto_cores(&[(0, 100), (1, 100)], &all, None), None);
        assert_eq!(auto_cores(&[], &all, None), None);
        assert_eq!(core_list("2,4-5,x"), [2, 4, 5]);
    }
}
