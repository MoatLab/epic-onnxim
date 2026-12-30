#include "Tensor.h"

#include <algorithm>
#include <cstring>

#include "Model.h"
#include "operations/Operation.h"

Tensor::Tensor(uint32_t src_node, const onnx::TensorProto &tensor_proto, int precision,
               bool produced = false) {
  _id = generate_id();
  _src_node = src_node;
  _name = tensor_proto.name();
  for (int64_t dim : tensor_proto.dims()) {
    if (dim < 0 || dim > UINT32_MAX) throw std::invalid_argument("invalid initializer shape");
    _dims.push_back(dim);
  }
  if (tensor_proto.data_type() == onnx::TensorProto::INT64) {
    if (tensor_proto.int64_data_size() > 0) {
      _values.emplace(tensor_proto.int64_data().begin(), tensor_proto.int64_data().end());
    } else {
      const std::string& raw = tensor_proto.raw_data();
      if (!raw.empty()) {
        _values.emplace(raw.size() / sizeof(int64_t));
        memcpy(_values->data(), raw.data(), _values->size() * sizeof(int64_t));
      } else if (std::find(_dims.begin(), _dims.end(), 0) != _dims.end()) {
        _values.emplace();  // A scalar shape is known, with zero entries.
      }
    }
  }
  spdlog::trace("Tensor: {}", _name);
  _produced = produced;
  _precision = precision;
  update_strides();
  _address = allocate_address(_size);
}

Tensor::Tensor(uint32_t src_node, std::string name, std::vector<uint32_t> &dims,
               int precision, bool produced = false) {
  _id = generate_id();
  _src_node = src_node;
  _name = name;
  _dims = dims;
  spdlog::trace("Tensor: {} {}", _name, dims);
  _produced = produced;
  _precision = precision;
  update_strides();
  _address = allocate_address(_size);
}

void Tensor::update_strides() {
  _size = _precision;
  _strides.resize(_dims.size());
  for (size_t k = _dims.size(); k > 0; --k) {
    size_t axis = row_major() ? k - 1 : _storage_order[k - 1];
    _strides[axis] = _size / _precision;
    auto dim = _dims[axis];
    if (dim && _size > UINT64_MAX / dim)
      throw std::overflow_error("tensor byte size overflow: " + _name);
    _size *= dim;
  }
}

void Tensor::set_storage_order(std::vector<uint32_t> order) {
  std::vector<uint32_t> sorted = order;
  std::sort(sorted.begin(), sorted.end());
  for (uint32_t i = 0; i < sorted.size(); i++)
    if (sorted.size() != _dims.size() || sorted[i] != i)
      throw std::runtime_error(fmt::format("Tensor {}: storage order {} is not a permutation of rank {}", _name, order, _dims.size()));
  bool identity = true;
  for (uint32_t i = 0; i < order.size(); i++)
    identity = identity && order[i] == i;
  _storage_order = identity ? std::vector<uint32_t>{} : order;
  update_strides();
}

void Tensor::add_child_node(Operation *op) {
  _child_nodes.push_back(op->get_id());
}

void Tensor::print_tensor() {
  spdlog::info("Tensor: {} {} {} {}", _name, _src_node, _dims, _size);
}
