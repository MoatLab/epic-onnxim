#pragma once

#include "Operation.h"
#include "Lines.h"

class Gemm : public Operation {
 public:
  Gemm(SimulationConfig config, Model* model, onnx::NodeProto& node, uint32_t target_core);

 protected:
  // A [rows, depth], B [depth, columns], Y [rows, columns].
  // Rows include the batch axes of A. A vector has one implicit axis.
  struct Matrix {
    Tensor* tensor;
    int row_axis, col_axis;
    Lines block(const SimulationConfig& config, uint32_t row, uint32_t col,
                uint32_t rows, uint32_t cols) const;
  };
  Matrix _a, _b, _y;
  uint32_t _rows, _columns, _depth;
  bool _has_bias;
};
