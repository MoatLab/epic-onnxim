#include "Interconnect.h"

SimpleInterconnect::SimpleInterconnect(SimulationConfig config)
  :  _latency(config.icnt_latency) {
  spdlog::info("Initialize SimpleInterconnect");
  _cycles = 0;
  _config = config;
  _n_nodes = config.num_cores * _config.icnt_injection_ports_per_core + config.dram_channels;
  _in_buffers.resize(_n_nodes);
  _out_buffers.resize(_n_nodes);
  _pending.resize(_n_nodes);
  _rr_next_src.resize(_n_nodes);
  for(int node = 0; node < _n_nodes; node++) {
    _in_buffers.at(node).resize(_n_nodes);
    _rr_next_src[node] = 0;
  }
}


bool SimpleInterconnect::running() {
  return _waiting != 0;
}

void SimpleInterconnect::cycle() {
  for(int dest = 0; _waiting && dest < _n_nodes; dest++) {
    if (!_pending[dest]) continue;
    int src_start = _rr_next_src[dest];

    for(int i = 0; i < _n_nodes; i++) {
      int src = (src_start + i) % _n_nodes;

      if (!_in_buffers[src][dest].empty() &&
          _in_buffers[src][dest].front().finish_cycle <= _cycles) {

        _out_buffers[dest].push(_in_buffers[src][dest].front().access);
        _in_buffers[src][dest].pop();
        _rr_next_src[dest] = (src + 1) % _n_nodes;
        --_pending[dest];
        --_waiting;
        break;
      }
    }
  }
  _cycles++;
}

void SimpleInterconnect::push(uint32_t src, uint32_t dest, MemoryAccess* request) {
  SimpleInterconnect::Entity entity;
  if(_in_buffers[src][dest].empty())
    entity.finish_cycle =  _cycles + _latency;
  else
    entity.finish_cycle =  _in_buffers[src][dest].back().finish_cycle + 1;
  ++_pending[dest];
  ++_waiting;
  entity.access = request;
  _in_buffers[src][dest].push(entity);
}

bool SimpleInterconnect::is_full(uint32_t nid, MemoryAccess* request) {
  return false;
}

bool SimpleInterconnect::is_empty(uint32_t nid) {
  return _out_buffers[nid].empty();
}

MemoryAccess* SimpleInterconnect::top(uint32_t nid) {
  assert(!is_empty(nid));
  return _out_buffers[nid].front();
}

void SimpleInterconnect::pop(uint32_t nid) {
  _out_buffers[nid].pop();
}
