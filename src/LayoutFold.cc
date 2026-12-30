#include "LayoutFold.h"

#include <set>

namespace {

int64_t int_attribute(const onnx::NodeProto& node, const std::string& name, int64_t fallback) {
  for (auto& attribute : node.attribute())
    if (attribute.name() == name)
      return attribute.i();
  return fallback;
}

std::vector<uint32_t> perm_of(const onnx::NodeProto& node) {
  for (auto& attribute : node.attribute())
    if (attribute.name() == "perm")
      return std::vector<uint32_t>(attribute.ints().begin(), attribute.ints().end());
  return {};
}

/* Operand `input` of `node`, a tensor of rank `rank`, may be stored in any axis
 * order: the node's load address generation goes through the storage order. */
bool reads_permuted(const onnx::NodeProto& node, int input, size_t rank) {
  const std::string& op = node.op_type();
  if (op == "Transpose" || op == "MaxPool")
    return input == 0;
  if (op == "Conv")
    return input <= 1 && rank == 4 && int_attribute(node, "group", 1) == 1;
  if (op == "Gemm" || op == "MatMul")
    return input <= 1 && rank == 2;
  return false;
}

/* The result of `node`, of rank `rank`, may be written in any axis order. */
bool writes_permuted(const onnx::NodeProto& node, size_t rank) {
  const std::string& op = node.op_type();
  if (op == "MaxPool")
    return true;
  if (op == "Conv")
    return rank == 4 && int_attribute(node, "group", 1) == 1;
  if (op == "Gemm" || op == "MatMul")
    return rank == 2;
  return false;
}

bool is_identity(const std::vector<uint32_t>& order) {
  for (uint32_t i = 0; i < order.size(); i++)
    if (order[i] != i)
      return false;
  return true;
}

}  // namespace

LayoutFold plan_layout_fold(const onnx::GraphProto& graph) {
  LayoutFold plan;
  std::set<std::string> graph_io;
  for (auto& value : graph.input())
    graph_io.insert(value.name());
  for (auto& tensor : graph.initializer())
    graph_io.insert(tensor.name());
  for (auto& value : graph.output())
    graph_io.insert(value.name());
  std::map<std::string, int> producer;
  std::map<std::string, std::vector<std::pair<int, int>>> consumers;
  for (int i = 0; i < graph.node_size(); i++) {
    for (auto& output : graph.node(i).output())
      producer[output] = i;
    for (int j = 0; j < graph.node(i).input_size(); j++)
      if (!graph.node(i).input(j).empty())
        consumers[graph.node(i).input(j)].push_back({i, j});
  }
  auto all_read_permuted = [&](const std::string& tensor, size_t rank, int except) {
    for (auto [node, input] : consumers[tensor])
      if (node != except && !reads_permuted(graph.node(node), input, rank))
        return false;
    return true;
  };
  auto consumer_names = [&](const std::string& tensor) {
    std::vector<std::string> names;
    for (auto [node, input] : consumers[tensor])
      names.push_back(graph.node(node).output(0));
    return names;
  };
  auto order_of = [&](const std::string& tensor, size_t rank) {
    auto it = plan.storage_order.find(tensor);
    if (it != plan.storage_order.end())
      return it->second;
    std::vector<uint32_t> identity(rank);
    for (uint32_t i = 0; i < rank; i++)
      identity[i] = i;
    return identity;
  };

  /* Producer side first: it leaves the Transpose result row-major, so a Reshape
   * of it stays a view. One Transpose per producer result. */
  std::set<std::string> rewritten;
  for (int i = 0; i < graph.node_size(); i++) {
    const onnx::NodeProto& node = graph.node(i);
    std::vector<uint32_t> perm = perm_of(node);
    if (node.op_type() != "Transpose" || perm.empty())
      continue;
    const std::string& x = node.input(0);
    if (graph_io.contains(x) || !producer.contains(x) || rewritten.contains(x))
      continue;
    if (!writes_permuted(graph.node(producer[x]), perm.size()) || !all_read_permuted(x, perm.size(), i))
      continue;
    /* y = Transpose(x) row-major: y's axis k is x's axis perm[k], so x is stored
     * in the order perm. */
    if (!is_identity(perm))
      plan.storage_order[x] = perm;
    rewritten.insert(x);
    plan.folded_into[i] = {graph.node(producer[x]).output(0)};
  }

  for (int i = 0; i < graph.node_size(); i++) {
    const onnx::NodeProto& node = graph.node(i);
    if (plan.folded_into.contains(i))
      continue;
    const std::string& x = node.input(0);
    const std::string& y = node.output(0);
    if (node.op_type() == "Transpose") {
      std::vector<uint32_t> perm = perm_of(node);
      if (perm.empty())
        continue;
      std::vector<uint32_t> inverse(perm.size());
      for (uint32_t k = 0; k < perm.size(); k++)
        inverse[perm[k]] = k;
      std::vector<uint32_t> order;
      for (uint32_t axis : order_of(x, perm.size()))
        order.push_back(inverse[axis]);
      if (!is_identity(order)) {
        if (graph_io.contains(y) || !all_read_permuted(y, perm.size(), -1))
          continue;
        plan.storage_order[y] = order;
      }
    } else if (node.op_type() == "Reshape" || node.op_type() == "Flatten") {
      if (plan.storage_order.contains(x))
        continue;
    } else {
      continue;
    }
    std::vector<std::string> into = consumer_names(y);
    plan.folded_into[i] = into.empty() ? std::vector<std::string>{x} : into;
  }
  return plan;
}
