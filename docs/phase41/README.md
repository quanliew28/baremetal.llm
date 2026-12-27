# Phase 41 · Distributed inference across API workers

A [Python coordinator](../../tools/phase41/pool.py) on the host assigns independent prompts to one or more copies of the [phone API](../phase36/OPENAI-API.md). Each worker runs the whole model and owns its KV cache. This supports batch inference and optional synthesis of partial answers. A single model must fit on each worker. There is no cross-device layer or tensor partitioning.

## Run locally

From the repository root, with the SmolLM2 135M Instruct Q4_0 model in `models/` and Python 3.9 or later, run

```sh
python3 -B tools/phase41/test_pool.py
cargo build --locked --release -p platform-hosted --example api_server
python3 -B tools/phase41/smoke.py
```

The smoke test starts two new loopback servers with their own models and temporary keys. It sends three prompts, checks both workers handled requests, combines the answers, compares one response with single-worker greedy output, and checks failover with an invalid test key. It shuts down both processes. This test does not contact a phone. For the separate physical USB experiment see [distributed inference](../DISTRIBUTED.md).

## Connect phones

1. Use the [API setup](../phase36/OPENAI-API.md) on each intended worker. Obtain its existing API key and exact model ID. The coordinator never creates or revokes phone keys.
2. Configure only trusted endpoints in a copy of [peers.example.json](../../tools/phase41/peers.example.json). Set the matching environment variables privately. Keep keys out of the JSON file. All listed peers can receive prompts, including retries. The optional reducer also receives the partial answers.
3. Each device needs a distinct reachable address. For direct USB use `http://192.168.77.1` without `usb_forward`. For two devices presenting the same address, arrange independent loopback tunnels to the two USB interfaces. Set `usb_forward` to true on those loopback endpoints so the phone receives its expected Host header. The sample assumes ports 8077 and 8078 are already forwarded. HTTP carries keys and text in cleartext. Use isolated USB links or a protected tunnel. HTTPS uses the system certificate checks.
4. Submit one prompt per line. The following example combines two answers into a third model call.

```sh
printf '%s\n' 'List two uses of solar energy.' 'List two uses of wind energy.' |
  python3 -B tools/phase41/pool.py peers.json smollm2-135m-instruct-q4_0 \
    --tokens 64 --timeout 60 --reduce 'Combine these into one short list.'
```

Omit `--reduce` for independent results. Standard output is one JSON object with input indices, workers, attempts, finish reasons, generation request times in milliseconds and errors. A missing result causes a nonzero exit. Check `finish` for token-limit truncation. A capped answer may still be included in synthesis.

## Scheduling and limits

- The coordinator checks `/health` and `/v1/models` before sending prompts. It skips busy peers and requires the requested model ID. Matching IDs do not prove identical weights.
- Each endpoint receives one job at a time. The next free worker takes the next prompt. Output order follows the input.
- Transport failures and HTTP 429, 502, 503 or 504 remove that worker for the batch. Its job can run again on another eligible worker. A lost response can mean duplicate computation. Other request errors are reported without replay. Missing results block synthesis.
- Limits are 16 peers, 256 prompts, 32 KiB per prompt, 128 generated tokens per call, and 1 MiB per response. The timeout covers socket operations. Redirects are refused.
- The two-process test demonstrates orchestration and repeatability on ARM64. It does not measure answer quality, physical network performance or multi-phone speedup. No second physical handset was available.
