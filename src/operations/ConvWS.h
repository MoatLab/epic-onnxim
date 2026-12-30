#pragma once

#include "Conv.h"

class ConvWS : public Conv {
 public:
  using Conv::Conv;
  virtual void initialize_tiles(MappingTable& mapping_table) override;

 protected:
  void initialize_instructions(Tile* tile, const Mapping& mapping) override;
};
