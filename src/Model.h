#pragma once

#include "Common.h"
#include "helper/HelperFunctions.h"
#include "operations/Operation.h"
#include "Tensor.h"
#include "Mapping.h"
class Model {
  public:
    Model(std::string onnx_path, json model_config, SimulationConfig config, std::string name);
    virtual ~Model() = default;
    uint32_t get_id() { return _id; }
    json get_model_config() { return _model_config; }
    Tensor* get_tensor(uint32_t id);
    Tensor* find_tensor(std::string name);
    uint32_t get_root_node_id() { return _root_node_id; }
    void add_tensor(std::unique_ptr<Tensor> tensor);
    void set_layer_finish(uint32_t id); 

    std::string get_name() { return _name; }
    Operation* get_executable_tile();
    uint64_t get_request_time() const { return _request_time; }
    void set_request_time(uint64_t request_time) { _request_time=request_time; }
    bool check_finish();

    void initialize_model();
  protected:

    uint32_t _id;
    MappingTable _mapping_table;
    json _model_config;
    std::string _onnx_path;
    std::string _name;
    uint32_t _root_node_id;
    std::map<uint32_t, std::unique_ptr<Operation>> _operation_map;
    std::map<uint32_t, std::unique_ptr<Tensor>> _tensor_map;
    std::vector<Operation*> _executable_layer;
    SimulationConfig _config;
    uint32_t _target_core = 0;
    uint64_t _request_time = 0;   // pico second
    bool check_exist_in_exeutable(uint32_t id);
};
