#include <fstream>
#include <chrono>
#include <filesystem>

#include "Simulator.h"
#include "helper/CommandLineParser.h"
#include "operations/OperationFactory.h"

namespace fs = std::filesystem;

static json read_json(const CommandLineParser& args, const char* option) {
  std::string path;
  args.set_if_defined(option, &path);
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open --" + std::string(option) + " file: " + path);
  return json::parse(file);
}

int main(int argc, char** argv) try {
  auto start = std::chrono::steady_clock::now();
  CommandLineParser cmd_parser;
  cmd_parser.add_command_line_option<std::string>(
      "config", "Path for hardware configuration file");
  cmd_parser.add_command_line_option<std::string>(
      "models_list", "Path for the models list file");
  cmd_parser.add_command_line_option<std::string>(
      "log_level", "Set for log level [trace, debug, info], default = info");
  cmd_parser.add_command_line_option<std::string>(
      "stats_out", "Write one JSON line per layer and one per model to this file");

  cmd_parser.add_command_line_option<std::string>("model", "Path to a single ONNX protobuf");
  cmd_parser.add_command_line_option<std::string>("dims", "JSON object binding dimensions for --model");
  cmd_parser.add_command_line_option<std::string>("summary_out", "Write model totals as JSON lines");
  cmd_parser.parse(argc, argv);
  cmd_parser.print_help_message_if_required();
  const char* home = std::getenv("ONNXIM_HOME");
  auto models = fs::path(home ? home : ".") / "models";
  std::string level = "info";
  cmd_parser.set_if_defined("log_level", &level);
  if (level == "trace")
    spdlog::set_level(spdlog::level::trace);
  else if (level == "debug")
    spdlog::set_level(spdlog::level::debug);
  else if (level == "info")
    spdlog::set_level(spdlog::level::info);

  auto config = initialize_config(read_json(cmd_parser, "config"));
  cmd_parser.set_if_defined("stats_out", &config.stats_out);
  cmd_parser.set_if_defined("summary_out", &config.summary_out);
  OperationFactory::initialize(config);

  auto simulator = std::make_unique<Simulator>(config);
  std::string path, dims = "{}", list;
  cmd_parser.set_if_defined("model", &path);
  cmd_parser.set_if_defined("dims", &dims);
  cmd_parser.set_if_defined("models_list", &list);
  if (path.empty() == list.empty())
    throw std::invalid_argument("pass either --model or --models_list");
  if (!path.empty()) {
    auto bindings = json::parse(dims);
    if (!bindings.is_object()) throw std::invalid_argument("--dims must be a JSON object");
    simulator->register_model(std::make_unique<Model>(path, bindings, config, fs::path(path).stem()));
  } else {
    auto models_list = read_json(cmd_parser, "models_list");
    for (const auto& model_config : models_list.at("models")) {
      std::string name = model_config.at("name");
      auto file = models / name / (name + ".onnx");
      simulator->register_model(std::make_unique<Model>(file, model_config, config, name));
    }
  }
  simulator->run_simulator();

  auto end = std::chrono::steady_clock::now();
  std::chrono::duration<double> duration = end - start;
  spdlog::info("Simulation time: {:2f} seconds", duration.count());
  spdlog::info("Total tile: {}, simulated tile per seconds(TPS): {:3f}",
    simulator->get_number_tile(), duration.count() > 0 ? simulator->get_number_tile() / duration.count() : 0.0);
  return 0;
} catch (const std::exception& error) {
  spdlog::error("{}", error.what());
  return EXIT_FAILURE;
}
