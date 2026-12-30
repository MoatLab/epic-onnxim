#pragma once

#include "Gemm.h"

class GemmWS : public Gemm {
 public:
  using Gemm::Gemm;
  void initialize_tiles(MappingTable& mapping_table) override;
 private:
  void initialize_instructions(Tile* tile, const Mapping& mapping) override;
  void initialize_vector_tiles();
  Lines bias(uint32_t start, uint32_t count);
};
