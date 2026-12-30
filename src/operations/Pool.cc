#include "Pool.h"
#include "Window.h"

Pool::Pool(SimulationConfig config, Model* model, onnx::NodeProto& node, uint32_t target_core)
    : Operation(config, model, node, target_core) {
  const auto& shape = get_input(0)->get_dims();
  Window window(node);
  if (_optype == "GlobalAveragePool")
    window.kernel = {shape.at(Hdim), shape.at(Wdim)};
  if (node.output_size() > 1 && !node.output(1).empty())
    throw std::invalid_argument("MaxPool indices are not modelled");
  define_output(0, window.output(shape, Hdim));
  _window_elements = uint64_t(window.kernel[0]) * window.kernel[1];
}

void Pool::initialize_tiles(MappingTable&) {
  Tensor* input = get_input(0);
  // Charge one compare or accumulation per window slot, including padding.
  initialize_stream_tiles(_optype == "MaxPool" ? Opcode::COMP : Opcode::ADD, _window_elements,
                          {{input->get_address(), input->get_size()}});
}
