#include "Operation.h"

#include "../Model.h"

Operation::Operation(SimulationConfig config, Model* model,
                     onnx::NodeProto& node_proto, uint32_t target_core) {
  _id = generate_id();
  _model = model;
  _optype = node_proto.op_type();
  _name = node_proto.name();
  _proto = node_proto;
  _finish = false;
  _config = config;
  this->target_core = target_core;
  spdlog::trace("Node {} op_type {}", _name.c_str(), _optype.c_str());
  for (std::string input_proto : node_proto.input()) {
    /* Skip none input */
    if (input_proto == "")
      continue;

    Tensor* input_tensor = _model->find_tensor(input_proto);
    if (!input_tensor) throw std::invalid_argument("undefined ONNX input: " + input_proto);
    _inputs.push_back(input_tensor->get_id());
    input_tensor->add_child_node(this);
  }
  if (_config.layout == "NCHW") {
    Ndim = 0;
    Cdim = 1;
    Hdim = 2;
    Wdim = 3;
  } else if (_config.layout == "NHWC") {
    Ndim = 0;
    Cdim = 3;
    Hdim = 1;
    Wdim = 2;
  }
  Mdim = 0;
  Cdim_w = 1;
  Sdim = 2;
  Rdim = 3;
}

void Operation::initialize_mapped_tiles(const char* op, const Mapping& mapping) {
  const auto& out = mapping.tile_out_loop;
  int core = 0;
  // Keep all reductions for one output tile on the same core.
  for (uint32_t n = 0; n < out.N; ++n)
  for (uint32_t p = 0; p < out.P; ++p)
  for (uint32_t q = 0; q < out.Q; ++q)
  for (uint32_t m = 0; m < out.M; ++m) {
    for (uint32_t s = 0; s < out.S; ++s)
    for (uint32_t r = 0; r < out.R; ++r)
    for (uint32_t c = 0; c < out.C; ++c) {
      auto tile = std::make_unique<Tile>(Tile{
          .status = Tile::Status::INITIALIZED, .optype = op, .layer_id = _id,
          .batch = n, .Q = q, .P = p, .M = m, .C = c, .S = s, .R = r,
          .accum = s || r || c, .core_id = core});
      initialize_instructions(tile.get(), mapping);
      if (!tile->instructions.empty()) _tiles.push_back(std::move(tile));
    }
    core = (core + 1) % _config.num_cores;
  }
}

void Operation::set_finish() {
  for (auto id : _outputs) {
    Tensor* output = _model->get_tensor(id);
    output->set_produced();
  }
  _finish = true;
  spdlog::trace("layer {} finish", _name.c_str());
}

std::vector<uint32_t> Operation::get_child_nodes() {
  std::vector<uint32_t> result;
  for (auto id : _outputs) {
    Tensor* output = _model->get_tensor(id);
    spdlog::trace("num child nodes {}", output->num_child_nodes());
    for (int child = 0; child < output->num_child_nodes(); child++) {
      result.push_back(output->get_child_node(child));
    }
  }
  return result;
}

Tensor* Operation::get_input(int id) { return _model->get_tensor(_inputs.at(id)); }

Tensor* Operation::get_output(int id) {
  return _model->get_tensor(_outputs.at(id));
}

void Operation::add_input(int id) { 
  _inputs.push_back(id);
  _model->get_tensor(id)->add_child_node(this);
}

void Operation::add_output(int id) { 
  _outputs.push_back(id);
}

bool Operation::check_executable() {
  bool result = true;
  for (auto id : _inputs) {
    Tensor* input = _model->get_tensor(id);
    result = result && input->get_produced();
    spdlog::trace("Layer {}: Input {} Produced {}", _name.c_str(),
                  input->get_name().c_str(), input->get_produced());
  }
  return result;
}

std::deque<std::unique_ptr<Tile>>& Operation::get_tiles() {
  return _tiles;
}

void Operation::define_output(int index, std::vector<uint32_t> shape) {
  const auto& name = _proto.output(index);
  if (_model->find_tensor(name)) throw std::invalid_argument("duplicate ONNX output: " + name);
  auto output = std::make_unique<Tensor>(_id, name, shape, _config.precision, false);
  _outputs.push_back(output->get_id());
  _model->add_tensor(std::move(output));
}

/* A layer bound by SRAM traffic or by the vector units. The output is split
 * evenly over the cores in blocks of one vector instruction (lanes x
 * core_height elements); each core reads the same fraction of every range in
 * `reads`, runs `vector_op` over ops_per_output_elem operations per output
 * element when one is given, and writes its share of the output. Without a
 * vector op the layer is a copy: each written block waits for its read. */
void Operation::initialize_stream_tiles(std::optional<Opcode> vector_op, uint64_t ops_per_output_elem,
                                        std::vector<ByteRange> reads) {
  uint32_t num_cores = _config.num_cores;
  uint64_t line = _config.dram_req_size;
  uint64_t block_elems = (_config.core_config[target_core].vector_process_bit >> 3) *
                         _config.core_config[target_core].core_height;
  Tensor* output = get_output(0);
  uint64_t out_elems = output->num_elements();
  uint64_t out_bytes = out_elems * _config.precision;
  if (!vector_op && reads.empty())
    throw std::runtime_error(fmt::format("{} {}: a copy layer reads nothing", _optype, _name));

  auto lines_of = [&](addr_type base, uint64_t lo, uint64_t hi) {
    std::vector<addr_type> lines;
    for (uint64_t a = lo - lo % line; a < hi; a += line)
      lines.push_back(base + a);
    return lines;
  };
  uint32_t cores = std::min<uint64_t>(num_cores, out_elems);
  for (uint32_t core = 0; core < cores; core++) {
    uint64_t e0 = out_elems * core / cores, e1 = out_elems * (core + 1) / cores;
    uint64_t blocks = ceil_div(e1 - e0, block_elems);
    auto tile = std::make_unique<Tile>(Tile{.status = Tile::Status::INITIALIZED,
                                            .optype = _optype,
                                            .layer_id = _id,
                                            .accum = false,
                                            .core_id = (int)core});
    std::deque<std::unique_ptr<Instruction>> loads, stores;
    addr_type last_loaded = 0;
    for (uint64_t b = 0; b < blocks; b++) {
      uint64_t be0 = e0 + b * block_elems, be1 = std::min(e1, be0 + block_elems);
      std::vector<addr_type> srcs;
      for (size_t r = 0; r < reads.size(); r++) {
        uint64_t share0 = reads[r].bytes * core / cores, share1 = reads[r].bytes * (core + 1) / cores;
        uint64_t lo = share0 + (share1 - share0) * b / blocks, hi = share0 + (share1 - share0) * (b + 1) / blocks;
        if (lo == hi)
          continue;
        auto src_lines = lines_of(reads[r].base, lo, hi);
        addr_type sp = SPAD_BASE + (b * reads.size() + r) * line;
        loads.push_back(std::make_unique<Instruction>(Instruction{
            .opcode = Opcode::MOVIN, .dest_addr = sp, .size = (uint32_t)src_lines.size(),
            .src_addrs = src_lines, .operand_id = _INPUT_OPERAND + (uint32_t)r}));
        srcs.push_back(sp);
        last_loaded = sp;
      }
      addr_type result = last_loaded;
      if (vector_op || last_loaded == 0) {
        /* A copy block with nothing read before it is a fill. */
        result = ACCUM_SPAD_BASE + b * line;
        stores.push_back(std::make_unique<Instruction>(Instruction{
            .opcode = vector_op.value_or(Opcode::MOV), .dest_addr = result,
            .size = (uint32_t)ceil_div((be1 - be0) * _config.precision, line),
            .compute_size = (uint32_t)((be1 - be0) * (vector_op ? ops_per_output_elem : 1)),
            .src_addrs = srcs}));
      }
      auto out_lines = lines_of(output->get_address(), be0 * _config.precision,
                                std::min(out_bytes, be1 * _config.precision));
      stores.push_back(std::make_unique<Instruction>(Instruction{
          .opcode = Opcode::MOVOUT, .dest_addr = result, .size = (uint32_t)out_lines.size(),
          .src_addrs = out_lines, .operand_id = _OUTPUT_OPERAND}));
    }
    for (auto& inst : loads)
      tile->instructions.push_back(std::move(inst));
    for (auto& inst : stores)
      tile->instructions.push_back(std::move(inst));
    _tiles.push_back(std::move(tile));
  }
}
