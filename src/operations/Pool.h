#pragma once

#include "Operation.h"

class Pool : public Operation {
 public:
  Pool(SimulationConfig config, Model* model, onnx::NodeProto& node, uint32_t target_core);
  void initialize_tiles(MappingTable&) override;
 private:
  uint64_t _window_elements;
};
