#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 - <<'PY'
import subprocess
import tempfile
from pathlib import Path

import onnx

def run(name, operation, a, b, result):
    model = directory / f"{name}.onnx"
    graph = f'''<ir_version: 8, opset_import: ["": 13]>
    {name} (float{a} x, float{b} w) => (float{result} y) {{ y = {operation}(x, w) }}'''
    onnx.save(onnx.parser.parse_model(graph), model)
    summary = directory / "summary.json"
    subprocess.run(["build/bin/Simulator", "--config", "configs/epic-csd-8ch-npu.json",
                    "--model", model, "--summary_out", summary], check=True, stdout=subprocess.DEVNULL)
    print(summary.read_text(), end="")

with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    for n in (32, 39, 96, 128):
        run(f"matmul_{n}", "MatMul", [n, n], [n, n], [n, n])
    for c, k in ((1, 2), (17, 35), (32, 64)):
        run(f"conv_{c}_{k}", "Conv <pads = [1,1,1,1]>", [1, c, 8, 8], [k, c, 3, 3], [1, k, 8, 8])
PY
