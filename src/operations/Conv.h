#pragma once

#include "Operation.h"
#include "Window.h"

class Conv : public Operation {
 public:
  Conv(SimulationConfig config, Model* model, onnx::NodeProto& node, uint32_t target_core);
 protected:
  Window _window;
  std::vector<uint32_t> _input_shape, _weight_shape, _conv_out_shape;
  std::optional<Window> _pool;
};
