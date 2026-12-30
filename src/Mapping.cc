#include "Mapping.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

static Mapping parse_mapping(const std::string& line) {
  Mapping mapping;
  std::istringstream levels(line);
  std::string level, token;
  unsigned index = 0;
  while (std::getline(levels, level, '-')) {
    std::istringstream fields(level);
    fields >> token;  // [T], [O], then one or more inner levels
    auto& loops = index == 0 ? mapping.total_loop :
                  index == 1 ? mapping.tile_out_loop : mapping.tile_in_loop;
    while (fields >> token) {
      auto count = std::stoul(token.substr(1));
      switch (token.front()) {
        case 'N': loops.N *= count; break;
        case 'C': loops.C *= count; break;
        case 'M': loops.M *= count; break;
        case 'S': loops.S *= count; break;
        case 'R': loops.R *= count; break;
        case 'Q': loops.Q *= count; break;
        case 'P': loops.P *= count; break;
        default: throw std::invalid_argument("unknown mapping dimension: " + token);
      }
    }
    ++index;
  }
  return mapping;
}

MappingTable::MappingTable(const std::string& path, const SimulationConfig& config)
    : _config(config) {
  std::ifstream file(path);
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty()) continue;
    auto mapping = parse_mapping(line);
    _mapping_table[mapping.total_loop] = mapping;
  }
}

const Mapping& MappingTable::at(const Mapping::LoopCounts& key, uint32_t target_core) {
  if (!key.N || !key.C || !key.M || !key.P || !key.Q || !key.S || !key.R)
    throw std::invalid_argument("mapping requires positive dimensions");
  auto it = _mapping_table.find(key);
  if (it != _mapping_table.end()) return it->second;
  bool gemm = key.P == 1 && key.Q == 1 && key.S == 1 && key.R == 1;
  auto mapping = gemm ? gemm_mapping(key, target_core) : conv_mapping(key);
  return _mapping_table.emplace(key, mapping).first->second;
}

Mapping MappingTable::gemm_mapping(const Mapping::LoopCounts& key, uint32_t target_core) const {
  uint32_t dim = _config.core_config[target_core].core_height;
  uint32_t num_cores = _config.num_cores;
  assert(_config.core_config[target_core].core_height==_config.core_config[target_core].core_width);
  uint32_t dim_I = key.N;
  uint32_t dim_J = key.M;
  uint32_t dim_K = key.C;
  uint32_t blocks_I = ceil_div(dim_I, dim);
  uint32_t blocks_J = ceil_div(dim_J, dim);

  /* One output tile per core, K whole: the I x J split over at most num_cores
   * tiles with the fewest array blocks on the busiest core; ties split I. */
  uint32_t tile_I = 1, tile_J = 1;
  uint32_t best = blocks_I * blocks_J;
  for (uint32_t ti = 1; ti <= std::min(blocks_I, num_cores); ti++) {
    uint32_t tj = std::min(blocks_J, num_cores / ti);
    uint32_t per_core = ceil_div(blocks_I, ti) * ceil_div(blocks_J, tj);
    if (per_core < best || (per_core == best && ti > tile_I)) {
      best = per_core;
      tile_I = ti;
      tile_J = tj;
    }
  }
  uint32_t inner_I = ceil_div(blocks_I, tile_I) * dim;
  uint32_t inner_J = ceil_div(blocks_J, tile_J) * dim;
  uint32_t inner_K = ceil_div(dim_K, dim) * dim;
  tile_I = ceil_div(dim_I, inner_I);
  tile_J = ceil_div(dim_J, inner_J);

  Mapping mapping;
  mapping.total_loop = {dim_I, dim_K, dim_J, 1, 1, 1, 1};
  mapping.tile_out_loop = {tile_I, 1, tile_J, 1, 1, 1, 1};
  mapping.tile_in_loop = {inner_I, inner_K, inner_J, 1, 1, 1, 1};
  spdlog::info("[GEMM] mapping: Total N:{} C:{} M:{}, Outer N:{} C:{} M:{}, Inner N:{} C:{} M:{}",
    mapping.total_loop.N, mapping.total_loop.C, mapping.total_loop.M,
    mapping.tile_out_loop.N, mapping.tile_out_loop.C, mapping.tile_out_loop.M,
    mapping.tile_in_loop.N, mapping.tile_in_loop.C, mapping.tile_in_loop.M);
  return mapping;
}

Mapping MappingTable::conv_mapping(const Mapping::LoopCounts& key) const {
  /* Output rows split over the cores; every other loop whole. */
  uint32_t rows = ceil_div(key.Q, _config.num_cores);
  Mapping mapping;
  mapping.total_loop = {key.N, key.C, key.M, key.S, key.R, key.Q, key.P};
  mapping.tile_out_loop = {1, 1, 1, 1, 1, ceil_div(key.Q, rows), 1};
  mapping.tile_in_loop = {key.N, key.C, key.M, key.S, key.R, rows, key.P};
  spdlog::info("[Conv] mapping: Total N:{} C:{} M:{} S:{} R:{} Q:{} P:{}, Outer Q:{}, Inner Q:{}",
    key.N, key.C, key.M, key.S, key.R, key.Q, key.P,
    mapping.tile_out_loop.Q, mapping.tile_in_loop.Q);
  return mapping;
}
