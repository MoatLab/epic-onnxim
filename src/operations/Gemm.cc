#include "Gemm.h"

Gemm::Gemm(SimulationConfig config, Model* model, onnx::NodeProto& node, uint32_t target_core)
    : Operation(config, model, node, target_core) {
  const auto& a = get_input(0)->get_dims();
  const auto& b = get_input(1)->get_dims();
  if (a.empty() || b.empty() || b.size() > 2)
    throw std::invalid_argument("MatMul requires a non-scalar input and shared matrix or vector weights");
  int last = int(a.size()) - 1;
  _a = {get_input(0), last - 1, last};
  _b = {get_input(1), 0, b.size() == 1 ? -1 : 1};
  for (const auto& attr : node.attribute()) {
    if (attr.name() == "transA" && attr.i()) std::swap(_a.row_axis, _a.col_axis);
    if (attr.name() == "transB" && attr.i()) std::swap(_b.row_axis, _b.col_axis);
  }
  _depth = a.at(_a.col_axis);
  if (!_depth || _depth != b.at(_b.row_axis))
    throw std::invalid_argument("MatMul requires equal, nonzero reduction dimensions");
  uint64_t rows = _a.tensor->num_elements() / _depth;
  if (rows > UINT32_MAX) throw std::overflow_error("MatMul row count overflow");
  _rows = rows;
  _columns = b.size() == 1 ? 1 : b[_b.col_axis];
  std::vector<uint32_t> shape(a.begin(), a.begin() + std::max(last - 1, 0));
  int row_axis = -1, col_axis = -1;
  if (a.size() > 1) {
    row_axis = shape.size();
    shape.push_back(a[_a.row_axis]);
  }
  if (b.size() > 1) {
    col_axis = shape.size();
    shape.push_back(_columns);
  }
  _has_bias = num_inputs() == 3;
  if (_has_bias && get_input(2)->num_elements() != _columns)
    throw std::invalid_argument("Gemm requires a bias per output column");
  define_output(0, shape);
  _y = {get_output(0), row_axis, col_axis};
}

Lines Gemm::Matrix::block(const SimulationConfig& config, uint32_t row, uint32_t col,
                          uint32_t rows, uint32_t cols) const {
  Lines lines(config, tensor->get_address());
  auto rs = row_axis < 0 ? 0 : tensor->stride(row_axis);
  auto cs = col_axis < 0 ? 0 : tensor->stride(col_axis);
  if (!tensor->row_major() && row_axis > 0 && col_axis != 0) {
    // Flattened batch axes can be physically separated after layout folding.
    const auto& shape = tensor->get_dims();
    for (uint32_t i = 0; i < rows; ++i) {
      uint32_t flat = row + i;
      uint64_t offset = col * cs;
      for (int axis = row_axis; axis >= 0; --axis) {
        offset += (flat % shape[axis]) * tensor->stride(axis);
        flat /= shape[axis];
      }
      lines.add(offset, cols, cs);
    }
    return lines;
  }
  uint64_t first = row * rs + col * cs;
  if (cols == 1 || (rows > 1 && rs < cs)) {
    std::swap(rs, cs);
    std::swap(rows, cols);
  }
  for (uint32_t i = 0; i < rows; ++i)
    lines.add(first + i * rs, cols, cs);
  return lines;
}
