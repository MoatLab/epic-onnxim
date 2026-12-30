#pragma once
#include "Common.h"
#include <optional>

class Model;
class Operation;

class Tensor {
 public:
  Tensor(uint32_t src_node, const onnx::TensorProto &tensor_proto, int precision, bool produced);
  Tensor(uint32_t src_node, std::string name, std::vector<uint32_t> &dims,
         int precision, bool produced);
  void add_child_node(Operation *op);

  uint32_t get_id() { return _id; }
  std::string get_name() { return _name; }
  uint32_t get_src_node() { return _src_node; }
  const std::vector<uint32_t>& get_dims() const { return _dims; }
  void set_produced() { _produced = true; }
  bool get_produced() { return _produced; }
  uint32_t num_child_nodes() { return _child_nodes.size(); }
  uint32_t get_child_node(uint32_t id) { return _child_nodes[id]; }
  /* Element values, known only for int64 initializers, bound dim inputs and
   * shape arithmetic over them. */
  bool has_values() { return _values.has_value(); }
  const std::vector<int64_t>& get_values() { return _values.value(); }
  void set_values(std::vector<int64_t> values) { _values = std::move(values); }
  uint64_t num_elements() const { return _size / _precision; }
  uint64_t stride(uint32_t axis) const { return _strides.at(axis); }
  /* Memory order of the logical axes, outermost first; empty is row-major.
   * Set by the layout pass (LayoutFold.h) before tiling. */
  void set_storage_order(std::vector<uint32_t> order);
  bool row_major() { return _storage_order.empty(); }
  uint32_t innermost_axis() { return row_major() ? _dims.size() - 1 : _storage_order.back(); }
  /* The tensor becomes a view of `source`'s bytes. */
  void alias(Tensor* source) { _address = source->_address; }

  addr_type get_address() { return _address; }
  uint64_t get_size() { return _size; }
  void print_tensor();

 private:
  void update_strides();
  std::vector<uint64_t> _strides;
  uint32_t _precision;
  bool _produced;
  uint32_t _id;
  std::string _name;
  std::vector<uint32_t> _dims;
  uint32_t _src_node;
  std::vector<uint32_t> _child_nodes;
  std::optional<std::vector<int64_t>> _values;
  std::vector<uint32_t> _storage_order;
  addr_type _address;
  uint64_t _size;
  friend Model;
};
