#include "DataMove.h"

#include "../Model.h"
#include "../Tensor.h"

int64_t DataMove::int_attribute(const std::string& name, int64_t fallback) {
  for (auto& attribute : _proto.attribute())
    if (attribute.name() == name)
      return attribute.i();
  return fallback;
}

static uint64_t elements_of(const std::vector<uint32_t>& shape) {
  uint64_t elements = 1;
  for (auto dim : shape)
    elements *= dim;
  return elements;
}

DataMove::DataMove(SimulationConfig config, Model* model, onnx::NodeProto& node_proto, uint32_t target_core)
    : Operation(config, model, node_proto, target_core) {
  Tensor* data = get_input(0);
  std::vector<uint32_t> in_shape = data->get_dims();
  std::vector<uint32_t> out_shape;
  auto values_of = [&](int input, const char* what) {
    if (_inputs.size() <= input || !get_input(input)->has_values())
      throw std::runtime_error(fmt::format("{} {}: {} is not a constant or bound input", _optype, _name, what));
    return get_input(input)->get_values();
  };

  if (_optype == "Identity") {
    out_shape = in_shape;
  } else if (_optype == "Transpose") {
    std::vector<int64_t> perm;
    for (auto& attribute : node_proto.attribute())
      if (attribute.name() == "perm")
        perm.assign(attribute.ints().begin(), attribute.ints().end());
    if (perm.empty())
      for (int i = in_shape.size() - 1; i >= 0; i--)
        perm.push_back(i);
    for (auto axis : perm)
      out_shape.push_back(in_shape.at(axis));
  } else if (_optype == "Reshape") {
    std::vector<int64_t> shape = values_of(1, "shape");
    int64_t known = 1;
    int infer = -1;
    for (size_t i = 0; i < shape.size(); i++) {
      int64_t dim = shape[i] == 0 ? in_shape.at(i) : shape[i];
      if (dim == -1)
        infer = i;
      else
        known *= dim;
      out_shape.push_back(dim == -1 ? 1 : dim);
    }
    if (infer >= 0 && !known) throw std::invalid_argument("ambiguous zero-size Reshape");
    if (infer >= 0)
      out_shape[infer] = elements_of(in_shape) / known;
    if (elements_of(out_shape) != elements_of(in_shape))
      throw std::runtime_error(fmt::format("Reshape {}: {} elements into shape {}", _name, elements_of(in_shape), out_shape));
  } else if (_optype == "Flatten") {
    int64_t axis = int_attribute("axis", 1);
    if (axis < 0)
      axis += in_shape.size();
    if (axis < 0 || axis > (int64_t)in_shape.size()) throw std::invalid_argument("invalid Flatten axis");
    out_shape = {1, 1};
    for (size_t i = 0; i < in_shape.size(); ++i) {
      auto& extent = out_shape[i >= axis];
      if (in_shape[i] && extent > UINT32_MAX / in_shape[i])
        throw std::overflow_error("Flatten dimension overflow");
      extent *= in_shape[i];
    }
  } else if (_optype == "Pad") {
    std::vector<int64_t> pads = values_of(1, "pads");
    if (pads.size() != 2 * in_shape.size())
      throw std::runtime_error(fmt::format("Pad {}: {} pads for rank {}", _name, pads.size(), in_shape.size()));
    for (size_t i = 0; i < in_shape.size(); i++)
      out_shape.push_back(in_shape[i] + pads[i] + pads[i + in_shape.size()]);
  } else if (_optype == "Gather") {
    int64_t axis = int_attribute("axis", 0);
    if (axis < 0)
      axis += in_shape.size();
    std::vector<uint32_t> indices = get_input(1)->get_dims();
    out_shape.assign(in_shape.begin(), in_shape.begin() + axis);
    out_shape.insert(out_shape.end(), indices.begin(), indices.end());
    out_shape.insert(out_shape.end(), in_shape.begin() + axis + 1, in_shape.end());
  } else {
    throw std::runtime_error(fmt::format("DataMove {}: unsupported op type {}", _name, _optype));
  }
  define_output(0, out_shape);

  uint64_t in_bytes = elements_of(in_shape) * _config.precision;
  if (_optype == "Gather") {
    /* The gathered rows, then the indices. */
    _reads.push_back({data->get_address(), elements_of(out_shape) * _config.precision});
    _reads.push_back({get_input(1)->get_address(), get_input(1)->num_elements() * _config.precision});
  } else {
    _reads.push_back({data->get_address(), in_bytes});
  }
  spdlog::trace("{} {}: {} -> {}", _optype, _name, in_shape, out_shape);
}

void DataMove::initialize_tiles(MappingTable& mapping_table) {
  initialize_stream_tiles(std::nullopt, 0, _reads);
}
