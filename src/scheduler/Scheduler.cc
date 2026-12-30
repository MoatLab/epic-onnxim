#include "Scheduler.h"

static std::ofstream open_output(const std::string& path) {
  if (path.empty()) return {};
  std::ofstream file(path);
  if (!file) throw std::runtime_error("cannot open output file " + path);
  return file;
}

Scheduler::Scheduler(const SimulationConfig& config, const cycle_type& cycle)
    : _cycle(cycle), _frequency(config.core_freq), _stats(open_output(config.stats_out)),
      _summary(open_output(config.summary_out)), _queues(config.num_cores) {
  if (config.scheduler_type != "simple")
    throw std::invalid_argument("invalid scheduler: " + config.scheduler_type);
}

void Scheduler::schedule_model(std::unique_ptr<Model> model) {
  _models.push_back(std::move(model));
  if (_models.size() == 1) {
    _model_start = _cycle;
    advance();
  }
}

void Scheduler::advance() {
  while (!_models.empty()) {
    Model& model = *_models.front();
    _layer = model.get_executable_tile();
    if (!_layer) {
      if (!model.check_finish())
        throw std::runtime_error("no executable layer in " + model.get_name());
      json line = {{"model", model.get_name()}, {"start_cycle", _model_start},
                   {"finish_cycle", _cycle}, {"total_cycles", _cycle - _model_start},
                   {"core_freq_mhz", _frequency}};
      spdlog::info("Model[{}] finished at cycle {}", model.get_name(), _cycle);
      if (_stats.is_open()) _stats << line.dump() << '\n';
      if (_summary.is_open()) _summary << line.dump() << '\n';
      _models.pop_front();
      _model_start = _cycle;
      continue;
    }
    spdlog::info("Start layer {}", _layer->get_name());
    _layer_start = _cycle;
    _tiles = 0;
    if (!_layer->get_tiles().empty()) {
      ++_rotation;
      start_phase(0);
      if (_pending) return;
    }
    // Folded views and zero-sized outputs need no core completion event.
    finish_layer();
  }
}

void Scheduler::start_phase(uint32_t offset) {
  auto& tiles = _layer->get_tiles();
  while (!tiles.empty()) {
    auto tile = std::move(tiles.front());
    tiles.pop_front();
    if (tile->status == Tile::Status::BAR) {
      if (_pending) break;
      continue;
    }
    auto core = tile->core_id == -1 ? offset + _next_core++ : tile->core_id + _rotation;
    tile->core_id = core % _queues.size();
    _queues[tile->core_id].push_back(std::move(tile));
    // Count queued work as well as issued tiles before any core can poll.
    ++_pending;
    ++_tiles;
  }
}

bool Scheduler::is_accum_tile(uint32_t core) const {
  return !_queues[core].empty() && _queues[core].front()->accum;
}

std::unique_ptr<Tile> Scheduler::get_tile(uint32_t core) {
  auto& queue = _queues[core];
  if (queue.empty()) return nullptr;
  auto tile = std::move(queue.front());
  queue.pop_front();
  spdlog::debug("Layer {} Core {} Get Tile at {}", _layer->get_name(), core, _cycle);
  return tile;
}

void Scheduler::finish_tile(uint32_t core, uint32_t layer) {
  if (!_pending || layer != _layer->get_id())
    throw std::logic_error("unexpected tile completion");
  spdlog::debug("Layer {} Core {} Finish Tile at {} Remain tile {}", layer, core, _cycle, _pending);
  if (--_pending) return;
  start_phase(core);
  if (_pending) return;
  finish_layer();
  advance();
}

void Scheduler::finish_layer() {
  spdlog::info("Layer {} finish at {}", _layer->get_name(), _cycle);
  Model& model = *_models.front();
  if (_stats.is_open()) {
    json line = {{"model", model.get_name()}, {"op", _layer->get_optype()},
                 {"name", _layer->get_name()}, {"output", _layer->get_output(0)->get_name()},
                 {"output_shape", _layer->get_output(0)->get_dims()},
                 {"input_shapes", json::array()}, {"start_cycle", _layer_start},
                 {"finish_cycle", _cycle}, {"cycles", _cycle - _layer_start}, {"tiles", _tiles}};
    for (uint32_t i = 0; i < _layer->num_inputs(); ++i)
      line["input_shapes"].push_back(_layer->get_input(i)->get_dims());
    if (!_layer->folded_into().empty()) line["folded_into"] = _layer->folded_into();
    _stats << line.dump() << '\n';
  }
  model.set_layer_finish(_layer->get_id());
  _layer = nullptr;
}
