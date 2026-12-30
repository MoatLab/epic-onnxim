#pragma once

#include <fstream>

#include "../Model.h"

// Models and layers run serially. A barrier separates phases within one layer.
class Scheduler {
 public:
  Scheduler(const SimulationConfig& config, const cycle_type& cycle);
  void schedule_model(std::unique_ptr<Model> model);
  std::unique_ptr<Tile> get_tile(uint32_t core);
  bool is_accum_tile(uint32_t core) const;
  void finish_tile(uint32_t core, uint32_t layer);
  bool empty() const { return _models.empty(); }

 private:
  void advance();
  void start_phase(uint32_t offset);
  void finish_layer();

  const cycle_type& _cycle;
  uint32_t _frequency;
  std::ofstream _stats, _summary;
  std::deque<std::unique_ptr<Model>> _models;
  std::vector<std::deque<std::unique_ptr<Tile>>> _queues;
  Operation* _layer = nullptr;
  cycle_type _model_start = 0, _layer_start = 0;
  uint32_t _next_core = 0, _rotation = 0;
  size_t _pending = 0, _tiles = 0;
};
