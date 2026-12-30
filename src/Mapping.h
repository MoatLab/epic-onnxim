#pragma once

#include <compare>
#include <map>
#include <string>

#include "Common.h"
#include "SimulationConfig.h"

struct Mapping {
  struct LoopCounts {
    uint32_t N = 1, C = 1, M = 1, S = 1, R = 1, Q = 1, P = 1;
    auto operator<=>(const LoopCounts&) const = default;
  };

  LoopCounts total_loop, tile_in_loop, tile_out_loop;
};

class MappingTable {
 public:
  MappingTable(const std::string& path, const SimulationConfig& config);
  const Mapping& at(const Mapping::LoopCounts& key, uint32_t target_core);

 private:
  Mapping gemm_mapping(const Mapping::LoopCounts& key, uint32_t target_core) const;
  Mapping conv_mapping(const Mapping::LoopCounts& key) const;

  std::map<Mapping::LoopCounts, Mapping> _mapping_table;
  SimulationConfig _config;
};
