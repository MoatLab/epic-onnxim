# ONNXim for Epic

Epic uses [ONNXim](https://github.com/PSAL-POSTECH/ONNXim) to estimate the
execution time of ONNX graphs on a single NPU. The [Epic configuration](configs/epic-csd-8ch-npu.json)
models four 1 GHz weight-stationary systolic cores sharing on-chip SRAM.

## Build and run

Build with a C++20 compiler and the system libraries. On Ubuntu 22.04 run

```sh
sudo apt-get install cmake g++ make libboost-program-options-dev libonnx-dev \
    libprotobuf-dev libspdlog-dev nlohmann-json3-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target Simulator -j8

build/bin/Simulator --config configs/epic-csd-8ch-npu.json \
    --model models/resnet18/resnet18.onnx --dims '{"batch_size":1}' \
    --stats_out layers.jsonl --summary_out totals.jsonl
```

Alternatively, `docker build -t epic-onnxim .` followed by `docker run --rm epic-onnxim` runs the same ResNet-18 graph and prints its timing summary.

Use `--dims` to bind symbolic dimensions and scalar INT64 inputs. For a list of
graphs, replace `--model` and `--dims` with `--models_list list.json`.
Each entry in `{"models":[{"name":"resnet18","batch_size":1}]}` selects
`models/<name>/<name>.onnx` under `ONNXIM_HOME` or the current directory.

`--summary_out` writes one JSON record per graph with `total_cycles` and
`core_freq_mhz`. `--stats_out` also includes per-layer timings and issued
tile counts, excluding barriers. Folded and empty layers take zero cycles.

### Running the Epic driver

The [Python driver](scripts/epic_onnxim.py) reads a JSON array from standard
input. Activate Epic's virtual environment, then install the driver and run
the same graph from `epic-onnxim/`.

```sh
python3 -m pip install -e scripts
echo '[{"graph":"models/resnet18/resnet18.onnx","dims":{"batch_size":1}}]' |
    python3 -m epic_onnxim --out run/npu
```

The driver prints the summary and saves it to `run/npu/stats/0-resnet18.json`.
The adjacent `.jsonl` file contains per-layer timings. Convert cycles to
nanoseconds with `total_cycles * 1000 / core_freq_mhz`. For an Epic-generated
graph, see the NPU example in `epic-stack/docs/toolchain.md`.

With the Python `onnx` package installed, `scripts/run_matmul_conv.sh`
prints one summary per matrix multiplication and convolution example.

## Timing model

- Both `dram_type` and `icnt_type` use `simple`. The `precision` setting
  determines allocation and traffic in bytes per element, including casts
  and indices. Epic uses two bytes. ONNX types determine shape metadata.
- MatMul accepts a batched left operand and a shared vector or matrix.
  Convolution requires `group=1`.
- Pooling supports 2-D windows, explicit padding and floor rounding.
  Average pooling charges one accumulation per window slot, including
  padding, with no separate division cost.

The simulator tiles GEMM and convolution automatically. To override a shape,
place `model.mapping` beside `model.onnx`. Each line specifies total loop
extents, outer tile counts and inner tile sizes, for example
`[T] N1 C512 M1000 - [O] N1 C1 M5 - [I] N1 C512 M248`.

## Citation

If you use ONNXim for your research, please cite the [ONNXim paper](https://ieeexplore.ieee.org/document/10726822).

```bibtex
@ARTICLE{10726822,
  author={Ham, Hyungkyu and Yang, Wonhyuk and Shin, Yunseon and Woo, Okkyun and Heo, Guseul and Lee, Sangyeop and Park, Jongse and Kim, Gwangsun},
  journal={IEEE Computer Architecture Letters},
  title={ONNXim: A Fast, Cycle-Level Multi-Core NPU Simulator},
  year={2024},
  volume={23},
  number={2},
  pages={219-222},
  keywords={Random access memory;Computational modeling;Vectors;Kernel;Tensors;Runtime;Libraries;Deep learning;Artificial neural networks;Systolic arrays;DNN inference;multi-tenancy;NPU;ONNX;simulator},
  doi={10.1109/LCA.2024.3484648}}
```
