#pragma once
#include "Common.h"

/* Graph-level layout pass, run on the ONNX graph before operations are built.
 *
 * A Transpose is folded into a neighbouring node when that node's address
 * generation can read or write the permuted element order itself; the
 * Transpose's result is then a view of its input's bytes (as `memref.transpose`
 * is a view with permuted strides).
 *  - Producer side: the input is written by a Conv, MaxPool, Gemm or MatMul
 *    whose other consumers all read permuted operands; that producer writes in
 *    the Transpose result's order (IREE DispatchCreation/TransposeGenericOps:
 *    the transpose happens on the output).
 *  - Consumer side: every consumer of the result reads permuted operands, or
 *    the composed order is row-major; the consumers address the input's bytes
 *    through the permutation (IREE LinalgExt/TransposeFusion: the transpose is
 *    composed into the consumer's indexing map).
 * A Reshape or Flatten of a row-major tensor is a view (memref
 * CollapseShapeOp::isGuaranteedCollapsible: an identity layout always
 * collapses). Graph inputs and outputs keep row-major storage. Every other
 * Transpose, Reshape and Flatten is a copy. */
struct LayoutFold {
  /* Memory order of logical axes, outermost first, of each tensor that is not
   * row-major. */
  std::map<std::string, std::vector<uint32_t>> storage_order;
  /* Folded node index -> output names of the nodes that absorb it. A folded
   * node's output is a view of its input 0. */
  std::map<int, std::vector<std::string>> folded_into;
};

LayoutFold plan_layout_fold(const onnx::GraphProto& graph);
