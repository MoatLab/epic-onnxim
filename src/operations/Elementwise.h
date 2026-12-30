#pragma once
#include "Operation.h"

/* Element-wise and reducing ops on the vector units: Add, Sub, Mul, Div, Max,
 * Neg, Cast, Concat, ConstantOfShape, ReduceSum. The output shape follows
 * ONNX (broadcasting included); each output element costs ops-per-element
 * vector operations, and every input is read once. */
class Elementwise : public Operation {
 public:
  Elementwise(SimulationConfig config, Model* model, onnx::NodeProto& node_proto, uint32_t target_core=0);
  virtual void initialize_tiles(MappingTable& mapping_table) override;

 private:
  Opcode _opcode;
  uint64_t _ops_per_elem = 1;
};
