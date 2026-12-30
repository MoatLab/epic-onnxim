#include "Conv.h"

Conv::Conv(SimulationConfig config, Model* model, onnx::NodeProto& node, uint32_t target_core)
    : Operation(config, model, node, target_core), _window(node) {
  for (const auto& attr : node.attribute()) {
    if (attr.name() == "group" && attr.i() != 1)
      throw std::invalid_argument("Conv: only group=1 is modelled");
    if (attr.name() == "pool") _pool.emplace(node, "pool_");
  }
  _input_shape = get_input(0)->get_dims();
  _weight_shape = get_input(1)->get_dims();
  if (_input_shape.size() != 4 || _weight_shape.size() != 4 ||
      _input_shape[Cdim] != _weight_shape[Cdim_w])
    throw std::invalid_argument("Conv: expected 4-D tensors with matching channels");
  std::vector<uint32_t> kernel{_weight_shape[Sdim], _weight_shape[Rdim]};
  if (_window.kernel.empty()) _window.kernel = kernel;
  if (_window.kernel != kernel) throw std::invalid_argument("Conv: kernel_shape disagrees with weights");
  _conv_out_shape = _window.output(_input_shape, Hdim);
  _conv_out_shape[Cdim] = _weight_shape[Mdim];
  if (_pool && (_pool->strides != _pool->kernel || _pool->pads != std::vector<uint32_t>(4, 0)))
    throw std::invalid_argument("fused pooling requires disjoint unpadded windows");
  define_output(0, _pool ? _pool->output(_conv_out_shape, Hdim) : _conv_out_shape);
}
