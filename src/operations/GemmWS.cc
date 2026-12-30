#include "GemmWS.h"

void GemmWS::initialize_tiles(MappingTable& mapping_table) {
  if (!_rows || !_columns) return;
  if (_rows == 1 || _columns == 1) {
    initialize_vector_tiles();
    return;
  }
  Mapping::LoopCounts key{.N = _rows, .C = _depth, .M = _columns};
  initialize_mapped_tiles("Gemm", mapping_table.at(key, target_core));
}

Lines GemmWS::bias(uint32_t start, uint32_t count) {
  Lines lines(_config, get_input(2)->get_address());
  if (_columns == 1) lines.add(0, 1);
  else lines.add(start, count);
  return lines;
}

void GemmWS::initialize_instructions(Tile* tile, const Mapping& mapping) {
  const auto& inner = mapping.tile_in_loop;
  const uint32_t row = tile->batch * inner.N, col = tile->M * inner.M, depth = tile->C * inner.C;
  if (row >= _rows || col >= _columns || depth >= _depth) return;
  const uint32_t rows = std::min(inner.N, _rows - row), cols = std::min(inner.M, _columns - col);
  const uint32_t reduction = std::min(inner.C, _depth - depth);
  const uint32_t step = _config.core_config[target_core].core_height;
  const uint64_t bytes = _config.precision;
  const auto weights = SPAD_BASE + uint64_t(inner.N) * inner.C * bytes;
  auto& loads = tile->instructions;
  std::deque<std::unique_ptr<Instruction>> compute;
  for (uint32_t m = 0; m < cols; m += step) {
    uint32_t width = std::min(step, cols - m);
    if (!tile->accum && _has_bias)
      loads.push_back(bias(col + m, width).transfer(Opcode::MOVIN, ACCUM_SPAD_BASE + m * bytes, _INPUT_OPERAND + 2));
    for (uint32_t k = 0; k < reduction; k += step) {
      uint32_t length = std::min(step, reduction - k);
      addr_type weight = weights + (uint64_t(m) * inner.C + k) * bytes;
      loads.push_back(_b.block(_config, depth + k, col + m, length, width)
                          .transfer(Opcode::MOVIN, weight, _INPUT_OPERAND + 1));
      for (uint32_t n = 0; n < rows; n += step) {
        uint32_t height = std::min(step, rows - n);
        addr_type input = SPAD_BASE + (uint64_t(n) * inner.C + k) * bytes;
        addr_type output = ACCUM_SPAD_BASE + (uint64_t(n) * inner.M + m) * bytes;
        if (!m)
          loads.push_back(_a.block(_config, row + n, depth + k, height, length)
                              .transfer(Opcode::MOVIN, input, _INPUT_OPERAND));
        compute.push_back(std::make_unique<Instruction>(Instruction{
            .opcode = Opcode::GEMM_PRELOAD, .dest_addr = output, .size = height,
            .compute_size = height, .src_addrs = {input, weight},
            .tile_m = width, .tile_k = length, .tile_n = height}));
        if (depth + k + length == _depth)
          compute.push_back(_y.block(_config, row + n, col + m, height, width)
                                .transfer(Opcode::MOVOUT, output, _OUTPUT_OPERAND));
      }
    }
  }
  for (auto& inst : compute) tile->instructions.push_back(std::move(inst));
}

// Split rows over cores, or split depth and reduce partial sums for short vectors.
void GemmWS::initialize_vector_tiles() {
  const bool left_vector = _rows == 1;
  const uint32_t rows = left_vector ? _columns : _rows;
  const uint32_t lanes = _config.core_config[target_core].vector_process_bit >> 3;
  const uint32_t block = lanes * _config.core_config[target_core].core_height;
  const uint32_t line = _config.dram_req_size;
  const bool contiguous = left_vector ? _b.col_axis >= 0 && _b.tensor->stride(_b.col_axis) == 1
                                      : _a.row_axis >= 0 && _a.tensor->stride(_a.row_axis) == 1;
  const bool split_depth = rows < _config.num_cores && _depth > 1;
  const uint32_t extent = split_depth ? _depth : rows;
  const uint32_t parts = std::min(_config.num_cores, extent);
  const uint64_t partials = uint64_t(parts) * rows;
  const auto base = split_depth ? allocate_address(partials * _config.precision) : 0;
  auto output = [&](uint32_t r, uint32_t count) {
    return left_vector ? _y.block(_config, 0, r, 1, count) : _y.block(_config, r, 0, count, 1);
  };
  for (uint32_t part = 0; part < parts; ++part) {
    uint32_t begin = uint64_t(part) * extent / parts, end = uint64_t(part + 1) * extent / parts;
    uint32_t r0 = split_depth ? 0 : begin, r1 = split_depth ? rows : end;
    uint32_t k0 = split_depth ? begin : 0, k1 = split_depth ? end : _depth;
    uint32_t r_step = std::min(r1 - r0, lanes);
    uint32_t k_step = std::min(k1 - k0, contiguous ? block / r_step : block);
    if (!contiguous) r_step = std::min(r1 - r0, block / k_step);

    auto tile = std::make_unique<Tile>(Tile{.status = Tile::Status::INITIALIZED,
        .optype = "GemmVector", .layer_id = _id, .core_id = (int)part});
    addr_type sp = SPAD_BASE, acc = ACCUM_SPAD_BASE;
    std::vector<addr_type> vectors;
    auto& loads = tile->instructions;
    std::deque<std::unique_ptr<Instruction>> compute;
    for (uint32_t r = r0; r < r1; r += r_step, acc += line) {
      uint32_t count = std::min(r_step, r1 - r);
      if (_has_bias && !split_depth)
        loads.push_back(bias(r, count).transfer(Opcode::MOVIN, acc, _INPUT_OPERAND + 2));
      for (uint32_t k = k0; k < k1; k += k_step) {
        uint32_t length = std::min(k_step, k1 - k);
        Lines matrix = left_vector ? _b.block(_config, k, r, length, count)
                                   : _a.block(_config, r, k, count, length);
        addr_type matrix_sp = sp;
        loads.push_back(matrix.transfer(Opcode::MOVIN, sp, _INPUT_OPERAND + left_vector));
        sp += line;
        if (r == r0) {
          Lines vector = left_vector ? _a.block(_config, 0, k, 1, length)
                                     : _b.block(_config, k, 0, length, 1);
          vectors.push_back(sp);
          loads.push_back(vector.transfer(Opcode::MOVIN, sp, _INPUT_OPERAND + !left_vector));
          sp += line;
        }
        compute.push_back(std::make_unique<Instruction>(Instruction{
            .opcode = Opcode::MAC, .dest_addr = acc, .size = ceil_div(count * _config.precision, line),
            .compute_size = count * length, .src_addrs = {matrix_sp, vectors[(k - k0) / k_step]}}));
      }
      Lines store = split_depth ? Lines(_config, base) : output(r, count);
      if (split_depth) store.add(uint64_t(part) * rows + r, count);
      compute.push_back(store.transfer(Opcode::MOVOUT, acc, _OUTPUT_OPERAND));
    }
    for (auto& inst : compute) tile->instructions.push_back(std::move(inst));
    _tiles.push_back(std::move(tile));
  }
  if (!split_depth) return;
  _tiles.push_back(std::make_unique<Tile>(Tile{.status = Tile::Status::BAR, .layer_id = _id}));
  auto tile = std::make_unique<Tile>(Tile{.status = Tile::Status::INITIALIZED,
      .optype = "GemmVectorReduce", .layer_id = _id, .core_id = 0});
  Lines partial(_config, base);
  partial.add(0, partials);
  tile->instructions.push_back(partial.transfer(Opcode::MOVIN, SPAD_BASE, _OUTPUT_OPERAND));
  std::vector<addr_type> sources{SPAD_BASE};
  if (_has_bias) {
    sources.push_back(SPAD_BASE + line);
    tile->instructions.push_back(bias(0, rows).transfer(Opcode::MOVIN, sources.back(), _INPUT_OPERAND + 2));
  }
  tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
      .opcode = Opcode::ADD, .dest_addr = ACCUM_SPAD_BASE,
      .size = ceil_div(rows * _config.precision, line),
      .compute_size = (parts - 1 + _has_bias) * rows, .src_addrs = std::move(sources)}));
  tile->instructions.push_back(output(0, rows).transfer(Opcode::MOVOUT, ACCUM_SPAD_BASE, _OUTPUT_OPERAND));
  _tiles.push_back(std::move(tile));
}
