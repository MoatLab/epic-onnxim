#include "OperationFactory.h"

#include "ConvWS.h"
#include "GemmWS.h"
#include "Operation.h"
#include "DataMove.h"
#include "Elementwise.h"
#include "Pool.h"

SimulationConfig OperationFactory::_config = SimulationConfig();

static const std::set<std::string> data_move_ops = {"Identity", "Pad", "Transpose", "Reshape", "Flatten", "Gather"};
static const std::set<std::string> elementwise_ops = {
    "Add", "Sub", "Mul", "Div", "Max", "Neg", "Cast", "Concat", "ConstantOfShape", "ReduceSum"};

void OperationFactory::initialize(SimulationConfig config) { _config = config; }

std::unique_ptr<Operation> OperationFactory::create_operation(
    Model* model, onnx::NodeProto& node_proto, uint32_t target_core) {
  const auto& op = node_proto.op_type();
  if (op == "Conv" || op == "FusedConv")
    return std::make_unique<ConvWS>(_config, model, node_proto, target_core);
  if (op == "Gemm" || op == "FusedGemm" || op == "MatMul")
    return std::make_unique<GemmWS>(_config, model, node_proto, target_core);
  if (op == "MaxPool" || op == "GlobalAveragePool" || op == "AdaptiveAveragePool" || op == "AveragePool")
    return std::make_unique<Pool>(_config, model, node_proto, target_core);
  if (data_move_ops.contains(op))
    return std::make_unique<DataMove>(_config, model, node_proto, target_core);
  if (elementwise_ops.contains(op))
    return std::make_unique<Elementwise>(_config, model, node_proto, target_core);
  throw std::runtime_error("unsupported op type " + op + " in node " + node_proto.name());
}
