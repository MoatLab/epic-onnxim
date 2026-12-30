#include <filesystem>
#include <fstream>
#include <set>
#include "Model.h"
#include "LayoutFold.h"
#include "operations/OperationFactory.h"

Model::Model(std::string onnx_path, json model_config, SimulationConfig config, std::string name)
    : _mapping_table(std::filesystem::path(onnx_path).replace_extension(".mapping"), config) {
  _onnx_path = onnx_path;
  _id = generate_id();
  _name = name;
  _root_node_id = generate_id();
  _config = config;
  _model_config = model_config;
  if (_model_config.contains("request_time"))
    _request_time = uint64_t(double(_model_config["request_time"]) * 1000 * 1000 * 1000); // Pico seconds
  else
    _request_time = 0;
  if (_model_config.contains("target_core")) {
    _target_core = uint32_t(_model_config["target_core"]);
  }
}

Tensor* Model::get_tensor(uint32_t id) {
  return _tensor_map[id].get();
}

Tensor* Model::find_tensor(std::string name) {
  for(auto const& [key, val]: _tensor_map) {
    if(val->_name == name) {
      return val.get();
    }
  }
  return nullptr;
}

void Model::add_tensor(std::unique_ptr<Tensor> edge) {
  _tensor_map[edge->get_id()] = std::move(edge);
}

/* Under layout NHWC the spatial operations index a 4-D activation as [N, H, W, C]
 * (Operation.cc); ONNX declares it [N, C, H, W]. */
static bool read_as_activation(const onnx::GraphProto& graph, const std::string& name) {
  static const std::set<std::string> spatial_ops = {
      "Conv", "FusedConv", "MaxPool", "GlobalAveragePool", "AveragePool", "AdaptiveAveragePool"};
  for (auto& node : graph.node())
    if (spatial_ops.contains(node.op_type()) && node.input_size() > 0 && node.input(0) == name)
      return true;
  return false;
}

void Model::initialize_model() {
  auto start = std::chrono::high_resolution_clock::now();
  if (_target_core >= _config.num_cores) throw std::invalid_argument("invalid target_core");
  onnx::ModelProto model_proto;
  std::ifstream file(_onnx_path, std::ios::binary);
  if (!file || !model_proto.ParseFromIstream(&file) || !model_proto.has_graph())
    throw std::runtime_error("cannot read ONNX graph: " + _onnx_path);
  const auto& graph = model_proto.graph();
  for (const auto& initializer : graph.initializer())
    add_tensor(std::make_unique<Tensor>(_root_node_id, initializer, _config.precision, true));

  for (const auto& input : graph.input()) {
    const auto& input_name = input.name();
    if (find_tensor(input_name)) continue;  // An initializer can also be a graph input.
    std::vector<uint32_t> input_dim;
    for (const auto& axis : input.type().tensor_type().shape().dim()) {
      int64_t value = axis.has_dim_value() ? axis.dim_value()
                                          : _model_config.at(axis.dim_param()).get<int64_t>();
      if (value < 0 || value > UINT32_MAX)
        throw std::invalid_argument("invalid input dimension: " + input_name);
      input_dim.push_back(value);
    }

    if (_config.layout == "NHWC" && input_dim.size() == 4 && read_as_activation(model_proto.graph(), input_name)) {
      uint32_t channel = input_dim.at(1);
      input_dim.erase(input_dim.begin() + 1);
      input_dim.push_back(channel);
    }

    auto input_tensor = std::make_unique<Tensor>(_root_node_id, input_name, input_dim, _config.precision, true);
    /* An index argument of the kernel: an int64[1] input bound by name in the models list. */
    if (input.type().tensor_type().elem_type() == onnx::TensorProto::INT64 &&
        _model_config.contains(input_name))
      input_tensor->set_values({int64_t(_model_config[input_name])});
    add_tensor(std::move(input_tensor));
  }

  std::vector<Operation*> op_of_node;
  for (auto& node_proto : *model_proto.mutable_graph()->mutable_node()) {
    auto node = OperationFactory::create_operation(this, node_proto, _target_core);
    op_of_node.push_back(node.get());
    _operation_map[node->get_id()] = std::move(node);
  }

  LayoutFold fold = plan_layout_fold(model_proto.graph());
  for (auto& [name, order] : fold.storage_order)
    find_tensor(name)->set_storage_order(order);
  for (auto& [node, into] : fold.folded_into) {
    Operation* op = op_of_node[node];
    op->_folded_into = into;
    op->get_output(0)->alias(op->get_input(0));
    spdlog::info("Layer {} {} -> {} folded into {}", op->get_optype(), op->get_input(0)->get_name(),
                 op->get_output(0)->get_name(), into);
  }

  for(auto& [key, val] : _operation_map) {
    if (val->folded_into().empty())
      val->initialize_tiles(_mapping_table);
  }

  for (auto& [key, val]: _operation_map) {
    if(val->check_executable()) {
      spdlog::debug("runnable op, {}", val->get_optype());
      _executable_layer.push_back(val.get());
    } 
  }

  /* Model initialization time measurement */
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> duration = end - start;
  spdlog::info("{} Model initialization time: {:2f} seconds", _onnx_path, duration.count());
}

void Model::set_layer_finish(uint32_t id) {
  _operation_map[id]->set_finish();
  for(auto op_id : _operation_map[id]->get_child_nodes()) {
    Operation* op = _operation_map[op_id].get();
    if(op->check_executable() && !check_exist_in_exeutable(op->get_id()))  {
      _executable_layer.push_back(op);
    }
  }

}

Operation* Model::get_executable_tile() {
  Operation* op = nullptr;
  if (_executable_layer.size()){
    op = _executable_layer.front();
    _executable_layer.erase(_executable_layer.begin());
  }
  return op;
}

bool Model::check_finish() {
  bool finish = true;
  for(auto const& [key, val] : _operation_map) {
    finish = finish && val->check_finish();
  }
  return finish;
}

bool Model::check_exist_in_exeutable(uint32_t op_id) {
  for(auto iter = _executable_layer.begin(); iter != _executable_layer.end(); iter ++) {
    if(op_id == (*iter)->get_id()) {
      return true;
    }
  }
  return false;
}
