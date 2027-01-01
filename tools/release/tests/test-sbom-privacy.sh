#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -B - <<'PY'
from sbom_privacy import contains_identifier as found

crate = 'pkg:cargo/gpu-runner@0.1.0'
assert not found(crate + ' "gpu_runner"', 'runner')
home = '/' + 'home/'
for private in ['runner', home + 'runner/work', 'my-gpu-runner', 'gpu-runner-local']:
    assert found(crate + ' ' + private, 'runner')
assert found(home + 'gpu-runner/', home)
assert found(crate, 'gpu-runner')
PY
