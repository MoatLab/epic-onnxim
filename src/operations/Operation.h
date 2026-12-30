#pragma once

#include <optional>

#include "../Common.h"
#include "../Mapping.h"
#include "../Tensor.h"

class Model;
class OpParser;

// Graph Node
class Operation {
 public:
  Operation(SimulationConfig config, Model* model, onnx::NodeProto& node_proto, uint32_t target_core);
  Operation(const Operation&) = delete;
  virtual ~Operation() = default;
  virtual void set_finish();

  virtual std::string get_name() { return _name; }
  virtual std::string get_optype() { return _optype; }
  virtual uint32_t get_id() { return _id; }
  virtual uint32_t num_inputs() { return _inputs.size(); }
  virtual Tensor* get_input(int id);
  virtual void add_input(int id);
  virtual void add_output(int id);
  virtual uint32_t num_outputs() { return _outputs.size(); }
  virtual Tensor* get_output(int id);
  virtual void set_model(Model* model) { _model=model; }
  virtual std::vector<uint32_t> get_child_nodes();
  virtual std::deque<std::unique_ptr<Tile>>& get_tiles();
  virtual void initialize_tiles(MappingTable& mapping_table) = 0;
  virtual bool check_executable();
  bool check_finish() { return _finish; };
  /* Output names of the nodes a folded node was absorbed into; empty when the
   * node runs. A folded node has no tiles and its output is a view. */
  const std::vector<std::string>& folded_into() { return _folded_into; }
  uint32_t target_core=0; // Targeted core id

 protected:
  void initialize_mapped_tiles(const char* op, const Mapping& mapping);
  virtual void initialize_instructions(Tile* tile, const Mapping& mapping) {}
  void define_output(int index, std::vector<uint32_t> shape);
  struct ByteRange { addr_type base; uint64_t bytes; };
  void initialize_stream_tiles(std::optional<Opcode> vector_op, uint64_t ops_per_output_elem,
                               std::vector<ByteRange> reads);
  static const uint32_t _INPUT_OPERAND = 100;
  static const uint32_t _OUTPUT_OPERAND = 200;
  uint32_t _id;
  std::string _name;
  std::string _optype;
  SimulationConfig _config;
  Model* _model;
  onnx::NodeProto _proto;
  std::vector<uint32_t> _inputs;
  std::vector<uint32_t> _outputs;
  std::deque<std::unique_ptr<Tile>> _tiles;

  int Ndim;    // Batch dimension of activation tensor (commoly 0)
  int Hdim;    // Height dimension of activation tensor
  int Wdim;    // Width dimension of activation tensor
  int Cdim;    // Channel dimension of activation tensor
  int Cdim_w;  // Channel dimension of weight tensor
  int Mdim;    // Output channel dimension of weight tensor
  int Sdim;    // Height dimension of weight tensor
  int Rdim;    // Width dimension of weight tensor

  bool _finish;
  std::vector<std::string> _folded_into;
  friend Model;
};
