#include "ConvWS.h"

#include "Lines.h"

void ConvWS::initialize_tiles(MappingTable& mapping_table) {
  spdlog::trace("initialize_tile {} ", _name);
  const auto& output_shape = _conv_out_shape;
  Mapping::LoopCounts key{.N = output_shape[Ndim],
                          .C = _weight_shape[Cdim_w],
                          .M = _weight_shape[Mdim],
                          .S = _weight_shape[Sdim],
                          .R = _weight_shape[Rdim],
                          .Q = output_shape[Hdim],
                          .P = output_shape[Wdim]};
  const auto& mapping = mapping_table.at(key, target_core);
  if (_pool && (mapping.tile_in_loop.P % _pool->kernel[1] || mapping.tile_in_loop.Q % _pool->kernel[0]))
    throw std::invalid_argument("fused pooling must fit within a convolution tile");
  initialize_mapped_tiles("Conv", mapping);
}

void ConvWS::initialize_instructions(Tile* tile, const Mapping& mapping) {
  int tout_n_offset = tile->batch * mapping.tile_in_loop.N;
  int tout_m_offset = tile->M * mapping.tile_in_loop.M;
  int tout_q_offset = tile->Q * mapping.tile_in_loop.Q;
  int tout_p_offset = tile->P * mapping.tile_in_loop.P;
  int tout_c_offset = tile->C * mapping.tile_in_loop.C;
  int tout_s_offset = tile->S * mapping.tile_in_loop.S;
  int tout_r_offset = tile->R * mapping.tile_in_loop.R;

  if (tout_n_offset >= mapping.total_loop.N ||
      tout_m_offset >= mapping.total_loop.M ||
      tout_q_offset >= mapping.total_loop.Q ||
      tout_p_offset >= mapping.total_loop.P ||
      tout_c_offset >= mapping.total_loop.C ||
      tout_s_offset >= mapping.total_loop.S ||
      tout_r_offset >= mapping.total_loop.R) {
    return;
  }
  int n_size = std::min(mapping.tile_in_loop.N, mapping.total_loop.N - tout_n_offset);
  int q_size = std::min(mapping.tile_in_loop.Q, mapping.total_loop.Q - tout_q_offset);
  int p_size = std::min(mapping.tile_in_loop.P, mapping.total_loop.P - tout_p_offset);
  int c_size = std::min(mapping.tile_in_loop.C, mapping.total_loop.C - tout_c_offset);
  int s_size = std::min(mapping.tile_in_loop.S, mapping.total_loop.S - tout_s_offset);
  int r_size = std::min(mapping.tile_in_loop.R, mapping.total_loop.R - tout_r_offset);

  int array_rows = _config.core_config[target_core].core_height;
  int loop_size = _config.core_config[target_core].core_width;

  auto* input = get_input(0);
  auto* weight = get_input(1);
  auto* output = get_output(0);

  /* Compute chunks: one output row by up to one array width of columns. */
  int q_loop_size = 1;
  int p_loop_size = loop_size;
  if (_pool) {
    q_loop_size = _pool->kernel[0];
    p_loop_size = _pool->kernel[1];
  }
  struct Chunk { int n, q, q_loop, p, p_loop; };
  std::vector<Chunk> chunks;
  for (int Ns = 0; Ns < n_size; Ns++)
    for (int Qs = 0; Qs < q_size; Qs += q_loop_size)
      for (int Ps = 0; Ps < p_size; Ps += p_loop_size)
        chunks.push_back({Ns, Qs, std::min(q_size - Qs, q_loop_size), Ps, std::min(p_size - Ps, p_loop_size)});

  /* im2col fold: the tile's (S, R, C) positions form one K dimension on the array
   * rows, ordered as the activation is stored (C innermost when channels are the
   * innermost stored axis, else R innermost), so a K block reads neighbouring
   * input elements. */
  struct KPos { int s, r, c; };
  std::vector<KPos> k_positions;
  bool channels_last = input->innermost_axis() == (uint32_t)Cdim;
  for (int outer = 0; outer < (channels_last ? s_size : c_size); outer++)
    for (int middle = 0; middle < (channels_last ? r_size : s_size); middle++)
      for (int inner = 0; inner < (channels_last ? c_size : r_size); inner++)
        k_positions.push_back(channels_last
            ? KPos{tout_s_offset + outer, tout_r_offset + middle, tout_c_offset + inner}
            : KPos{tout_s_offset + middle, tout_r_offset + inner, tout_c_offset + outer});
  int k_blocks = ceil_div(k_positions.size(), array_rows);
  int m_size = std::min(mapping.tile_in_loop.M, mapping.total_loop.M - tout_m_offset);
  auto act_sp_addr_of = [&](int k_block, int chunk) {
    return SPAD_BASE + ((addr_type)k_block * chunks.size() + chunk) * _config.dram_req_size;
  };
  addr_type weight_sp_base_addr = act_sp_addr_of(k_blocks, 0);
  auto weight_sp_addr_of = [&](int Ms, int k_block) {
    return _config.align_address(weight_sp_base_addr +
        (addr_type)((Ms / loop_size) * k_blocks + k_block) * array_rows * loop_size * _config.precision);
  };

  for (int Ms = 0; Ms < m_size; Ms += loop_size) {
    int m_loop = std::min(m_size - Ms, loop_size);
    for (int kb = 0; kb < k_blocks; ++kb) {
      Lines lines(_config, weight->get_address());
      int end = std::min((kb + 1) * array_rows, (int)k_positions.size());
      for (int i = kb * array_rows; i < end; ++i) {
        const auto& k = k_positions[i];
        if (_config.layout == "NHWC" && weight->row_major()) {
          // NHWC packs a block of output channels together.
          uint64_t padded = ceil_div(_weight_shape[Cdim_w], loop_size) * loop_size;
          uint64_t block = (tout_m_offset + Ms) / loop_size;
          lines.add(((block * _weight_shape[Sdim] + k.s) * _weight_shape[Rdim] + k.r) * padded + k.c, 1);
        } else {
          uint64_t offset = (tout_m_offset + Ms) * weight->stride(Mdim) + k.c * weight->stride(Cdim_w)
                            + k.s * weight->stride(Sdim) + k.r * weight->stride(Rdim);
          lines.add(offset, m_loop, weight->stride(Mdim));
        }
      }
      tile->instructions.push_back(lines.transfer(Opcode::MOVIN, weight_sp_addr_of(Ms, kb), _INPUT_OPERAND + 1));
    }
  }

  // Each position in K reads a strided run of columns. Clip padding once per run.
  std::vector<std::vector<bool>> act_loaded(k_blocks, std::vector<bool>(chunks.size()));
  for (int kb = 0; kb < k_blocks; ++kb) {
    int end = std::min((kb + 1) * array_rows, (int)k_positions.size());
    for (int ci = 0; ci < (int)chunks.size(); ++ci) {
      const Chunk& ch = chunks[ci];
      Lines lines(_config, input->get_address());
      for (int q = 0; q < ch.q_loop; ++q)
        for (int i = kb * array_rows; i < end; ++i) {
          const auto& k = k_positions[i];
          int64_t h = int64_t(tout_q_offset + ch.q + q) * _window.strides[0] - _window.pads[0]
                      + int64_t(k.s) * _window.dilations[0];
          if (h < 0 || h >= _input_shape[Hdim]) continue;
          int64_t step = _window.strides[1];
          int64_t w = (tout_p_offset + ch.p) * step - _window.pads[1] + int64_t(k.r) * _window.dilations[1];
          int64_t first = w < 0 ? (-w + step - 1) / step : 0;
          int64_t stop = std::min<int64_t>(ch.p_loop, (_input_shape[Wdim] - w + step - 1) / step);
          if (stop <= first) continue;
          uint64_t offset = (tout_n_offset + ch.n) * input->stride(Ndim) + k.c * input->stride(Cdim)
                            + h * input->stride(Hdim) + (w + first * step) * input->stride(Wdim);
          lines.add(offset, stop - first, step * input->stride(Wdim));
        }
      if (lines.empty()) continue;
      act_loaded[kb][ci] = true;
      tile->instructions.push_back(lines.transfer(Opcode::MOVIN, act_sp_addr_of(kb, ci), _INPUT_OPERAND));
    }
  }

  /* Compute */
  for (int Ms = 0; Ms < m_size; Ms += loop_size) {
    int m_loop = std::min(m_size - Ms, loop_size);
    for (int kb = 0; kb < k_blocks; kb++) {
      int k_loop = std::min((int)k_positions.size() - kb * array_rows, array_rows);
      addr_type weight_sp_addr = weight_sp_addr_of(Ms, kb);
      for (int ci = 0; ci < (int)chunks.size(); ci++) {
        const Chunk& ch = chunks[ci];
        int compute_size = ch.p_loop * ch.q_loop;
        std::vector<addr_type> src_addrs{weight_sp_addr};
        if (act_loaded[kb][ci])
          src_addrs.push_back(act_sp_addr_of(kb, ci));
        auto accum = ACCUM_SPAD_BASE + ((Ms / loop_size) * chunks.size() + ci) * _config.dram_req_size;
        tile->instructions.push_back(std::make_unique<Instruction>(
            Instruction{.opcode = ci == 0 ? Opcode::GEMM_PRELOAD : Opcode::GEMM,
                        .dest_addr = accum,
                        .size = (uint32_t)compute_size * _config.precision / _config.dram_req_size,
                        .compute_size = (uint32_t)compute_size,
                        .src_addrs = src_addrs,
                        .tile_m = static_cast<unsigned int>(m_loop),
                        .tile_k = static_cast<unsigned int>(k_loop),
                        .tile_n = static_cast<unsigned int>(compute_size)
                        }));

        if (kb + 1 != k_blocks || tile->C + 1 != mapping.tile_out_loop.C ||
            tile->R + 1 != mapping.tile_out_loop.R || tile->S + 1 != mapping.tile_out_loop.S)
          continue;
        Lines lines(_config, output->get_address());
        int h = tout_q_offset + ch.q, w = tout_p_offset + ch.p;
        if (_pool) {
          h /= q_loop_size;
          w /= p_loop_size;
        }
        uint64_t offset = (tout_n_offset + ch.n) * output->stride(Ndim)
                          + h * output->stride(Hdim) + w * output->stride(Wdim)
                          + (tout_m_offset + Ms) * output->stride(Cdim);
        for (int m = 0; m < m_loop; ++m)
          lines.add(offset + m * output->stride(Cdim), _pool ? 1 : ch.p_loop, output->stride(Wdim));
        tile->instructions.push_back(lines.transfer(_pool ? Opcode::MOVOUT_POOL : Opcode::MOVOUT,
                                                   accum, _OUTPUT_OPERAND));
      }
    }
  }
}
