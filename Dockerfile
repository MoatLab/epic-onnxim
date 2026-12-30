FROM ubuntu:22.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake g++ make libboost-program-options-dev libonnx-dev \
    libprotobuf-dev libspdlog-dev nlohmann-json3-dev
WORKDIR /src
COPY CMakeLists.txt .
COPY src src
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j2

FROM ubuntu:22.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    libboost-program-options1.74.0 libonnx1 libspdlog1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /onnxim
COPY --from=build /src/build/bin/Simulator /usr/local/bin/
COPY configs configs
COPY models/resnet18/resnet18.onnx models/resnet18/
ENTRYPOINT ["Simulator"]
CMD ["--config", "configs/epic-csd-8ch-npu.json", "--model", "models/resnet18/resnet18.onnx", "--dims", "{\"batch_size\":1}", "--summary_out", "/dev/stdout"]
