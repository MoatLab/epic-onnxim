"""Run a JSON array of compiled Epic graphs and dimensions from stdin on ONNXim."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ONNXIM = Path(__file__).resolve().parents[1]
CONFIG = ONNXIM / "configs/epic-csd-8ch-npu.json"
SIMULATOR = ONNXIM / "build/bin/Simulator"


def simulate(graph, dims, out, index, *, config=CONFIG, simulator=SIMULATOR):
    stats = out / "stats" / f"{index}-{graph.stem}.jsonl"
    stats.parent.mkdir(parents=True, exist_ok=True)
    summary = stats.with_suffix(".json")
    with stats.with_suffix(".log").open("w") as log:
        subprocess.run(
            [simulator, "--config", config, "--model", graph, "--dims", json.dumps(dims),
             "--stats_out", stats, "--summary_out", summary],
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    return json.loads(summary.read_text())


def compute_ns(graph, dims, out, index):
    stats = simulate(graph, dims, out, index)
    return round(stats["total_cycles"] * 1000 / stats["core_freq_mhz"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--simulator", type=Path, default=SIMULATOR)
    args = parser.parse_args()
    totals = [simulate(Path(job["graph"]).resolve(), job["dims"], args.out.resolve(), i,
                       config=args.config, simulator=args.simulator)
              for i, job in enumerate(json.load(sys.stdin))]
    json.dump(totals, sys.stdout)


if __name__ == "__main__":
    main()
