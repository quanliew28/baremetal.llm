# Phase 42 · Adaptive request scheduling

Use the [Phase 41 peer configuration](../phase41/README.md) and add `--adaptive`. Only configured, trusted peers can receive traffic.

```sh
printf '%s\n' 'Name a planet.' 'Name a star.' |
  python3 -B tools/phase41/pool.py peers.json smollm2-135m-instruct-q4_0 --adaptive
```

The coordinator probes health and the authenticated model list. This build adds a worker object with core count, free heap bytes, temperature in millidegrees Celsius and the device heat state. Zero cores or null readings indicate missing measurements. Heap space is distinct from total physical RAM.

- Each eligible worker gets an eight-token calibration request. The scheduler prefers higher completion tokens per wall-clock second among equally cool idle workers. Each new measurement contributes half of the updated rate. This includes network and prompt processing time.
- Each worker accepts one request at a time. Warm workers serve as reserves, one at a time. Hot and critical workers receive no new generation requests once observed. Health is checked before each job. Older servers and lost sensors allow scheduling without thermal information. Device-side thermal protection remains essential.
- Initially unavailable workers are checked again after every four completed jobs while work remains. Workers failing an assigned job with a transient error stay quarantined for the batch. Discovery stays within the configured list and ends if no workers can run.
- Standard error streams JSON progress events on scheduling changes. Utilization is the percentage of configured peers with an assigned job. Standard output includes the final per-peer rate, completed jobs, generated tokens and percentage of elapsed time spent on successful user and reduction requests. Calibration is excluded from job and token counts.

Run `python3 -B tools/phase41/test_pool.py` and the [two-server smoke test](../phase41/README.md). Thermal transitions use synthetic readings. No phone cluster speedup has been measured.

## Alpha 2 policies

`--policy` enables adaptive scheduling. Use `balanced` to keep warm workers in reserve, `performance` to allow concurrent warm workers, or `efficiency` for serial generation on workers reporting normal heat. Efficiency rejects unknown or missing heat readings. Calibration may still run in parallel. A newly warm worker is ranked again before receiving a prompt. All policies exclude hot and critical workers. These controls do not measure energy.
