#pragma once
#include "Operation.h"

/* Pad, Transpose, Reshape, Flatten, Gather: the output shape follows ONNX; the
 * time is the copy of the bytes read and written at the shared SRAM bandwidth,
 * unless the layout pass folds the node (LayoutFold.h). */
class DataMove : public Operation {
 public:
  DataMove(SimulationConfig config, Model* model, onnx::NodeProto& node_proto, uint32_t target_core=0);
  virtual void initialize_tiles(MappingTable& mapping_table) override;

 private:
  int64_t int_attribute(const std::string& name, int64_t fallback);
  std::vector<ByteRange> _reads;
};
