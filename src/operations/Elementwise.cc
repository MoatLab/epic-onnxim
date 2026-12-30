#include "Elementwise.h"

#include "../Model.h"
#include "../Tensor.h"

static std::vector<uint32_t> broadcast(std::vector<uint32_t> a, std::vector<uint32_t> b) {
  if (a.size() < b.size())
    std::swap(a, b);
  std::vector<uint32_t> out = a;
  for (size_t i = 0; i < b.size(); i++) {
    uint32_t& o = out[a.size() - b.size() + i];
    uint32_t d = b[i];
    if (o != d && o != 1 && d != 1)
      throw std::runtime_error(fmt::format("shapes {} and {} do not broadcast", a, b));
    if (o == 1) o = d;
  }
  return out;
}

Elementwise::Elementwise(SimulationConfig config, Model* model, onnx::NodeProto& node_proto, uint32_t target_core)
    : Operation(config, model, node_proto, target_core) {
  static const std::map<std::string, Opcode> binary = {
      {"Add", Opcode::ADD}, {"Sub", Opcode::ADD}, {"Mul", Opcode::MUL},
      {"Div", Opcode::DIV}, {"Max", Opcode::COMP}};
  auto attribute_of = [&](const std::string& name) -> const onnx::AttributeProto* {
    for (auto& attribute : _proto.attribute())
      if (attribute.name() == name)
        return &attribute;
    return nullptr;
  };
  std::vector<uint32_t> out_shape;
  std::vector<int64_t> out_values;

  if (binary.contains(_optype)) {
    _opcode = binary.at(_optype);
    out_shape = get_input(0)->get_dims();
    for (size_t i = 1; i < _inputs.size(); i++)
      out_shape = broadcast(out_shape, get_input(i)->get_dims());
  } else if (_optype == "Neg") {
    _opcode = Opcode::MUL;
    out_shape = get_input(0)->get_dims();
  } else if (_optype == "Cast") {
    _opcode = Opcode::MOV;
    out_shape = get_input(0)->get_dims();
  } else if (_optype == "Concat") {
    _opcode = Opcode::MOV;
    const onnx::AttributeProto* axis_attribute = attribute_of("axis");
    if (axis_attribute == nullptr)
      throw std::runtime_error(fmt::format("Concat {}: no axis", _name));
    out_shape = get_input(0)->get_dims();
    int64_t axis = axis_attribute->i() < 0 ? axis_attribute->i() + out_shape.size() : axis_attribute->i();
    bool values_known = true;
    for (size_t i = 0; i < _inputs.size(); i++) {
      if (i > 0)
        out_shape.at(axis) += get_input(i)->get_dims().at(axis);
      values_known = values_known && get_input(i)->has_values();
      if (values_known)
        out_values.insert(out_values.end(), get_input(i)->get_values().begin(), get_input(i)->get_values().end());
    }
    if (!values_known)
      out_values.clear();
  } else if (_optype == "ConstantOfShape") {
    _opcode = Opcode::MOV;
    if (!get_input(0)->has_values())
      throw std::runtime_error(fmt::format("ConstantOfShape {}: shape is not a constant or bound input", _name));
    for (int64_t dim : get_input(0)->get_values()) {
      if (dim < 0 || dim > UINT32_MAX) throw std::invalid_argument("invalid ConstantOfShape dimension");
      out_shape.push_back(dim);
    }
  } else if (_optype == "ReduceSum") {
    _opcode = Opcode::ADD;
    std::vector<uint32_t> in_shape = get_input(0)->get_dims();
    std::vector<int64_t> axes;
    if (_inputs.size() > 1) {
      if (!get_input(1)->has_values())
        throw std::runtime_error(fmt::format("ReduceSum {}: axes are not a constant", _name));
      axes = get_input(1)->get_values();
    }
    const onnx::AttributeProto* keepdims = attribute_of("keepdims");
    const onnx::AttributeProto* noop = attribute_of("noop_with_empty_axes");
    bool keep = keepdims == nullptr || keepdims->i() != 0;
    if (axes.empty() && !(noop != nullptr && noop->i() != 0))
      for (size_t i = 0; i < in_shape.size(); i++)
        axes.push_back(i);
    std::vector<bool> reduced(in_shape.size(), false);
    for (int64_t axis : axes)
      reduced.at(axis < 0 ? axis + in_shape.size() : axis) = true;
    uint64_t in_elems = get_input(0)->num_elements(), out_elems = 1;
    for (size_t i = 0; i < in_shape.size(); i++) {
      if (!reduced[i])
        out_shape.push_back(in_shape[i]), out_elems *= in_shape[i];
      else if (keep)
        out_shape.push_back(1);
    }
    _ops_per_elem = out_elems ? in_elems / out_elems : 0;
  } else {
    throw std::runtime_error(fmt::format("Elementwise {}: unsupported op type {}", _name, _optype));
  }
  define_output(0, out_shape);
  if (!out_values.empty())
    get_output(0)->set_values(out_values);
  spdlog::trace("{} {}: output {}", _optype, _name, out_shape);
}

void Elementwise::initialize_tiles(MappingTable& mapping_table) {
  std::vector<ByteRange> reads;
  if (_optype != "ConstantOfShape")
    for (size_t i = 0; i < _inputs.size(); i++)
      reads.push_back({get_input(i)->get_address(), get_input(i)->num_elements() * _config.precision});
  initialize_stream_tiles(_opcode, _ops_per_elem, reads);
}
