#include "Sram.h"
#define NUM_PORTS 3

Sram::Sram(SimulationConfig config, const cycle_type& core_cycle, bool accum, uint32_t core_id)
    : _core_cycle(core_cycle) {
  _data_width = config.dram_req_size;
  _accum = accum;
}

bool Sram::check_hit(addr_type address, int buffer_id) {
  if (_cache_table[buffer_id].find(address) == _cache_table[buffer_id].end())
    return false;
  _cache_table[buffer_id].at(address).timestamp = _core_cycle;
  return _cache_table[buffer_id].at(address).valid;
}

bool Sram::check_allocated(addr_type address, int buffer_id) {
  return _cache_table[buffer_id].find(address) != _cache_table[buffer_id].end();
}

void Sram::cycle() {}

void Sram::flush(int buffer_id) {
  _cache_table[buffer_id].clear();
  spdlog::trace("{}SRAM[{}] Flush", _accum? "Acc-": "", buffer_id);
}

int Sram::prefetch(addr_type address, int buffer_id, size_t allocated_size,
                    size_t count) {
  if (_cache_table[buffer_id].find(address) != _cache_table[buffer_id].end()) {
    assert(!_accum || _cache_table[buffer_id].at(address).size == allocated_size);
    return 0;
  }

  _cache_table[buffer_id][address] = SramEntry{.valid = false,
                                               .size = allocated_size,
                                               .remain_req_count = count,
                                               .timestamp = _core_cycle};
  return 1;
}

void Sram::fill(addr_type address, int buffer_id) {
  assert(check_allocated(address, buffer_id));
  assert(_cache_table[buffer_id].at(address).remain_req_count > 0 &&
         !_cache_table[buffer_id].at(address).valid);
  _cache_table[buffer_id].at(address).remain_req_count--;
  if (_cache_table[buffer_id].at(address).remain_req_count == 0) {
    _cache_table[buffer_id].at(address).valid = true;
    spdlog::trace("MAKE valid {} {}F", buffer_id, address);
  }
}

void Sram::count_up(addr_type address, int buffer_id) {
  assert(check_allocated(address, buffer_id));
  _cache_table[buffer_id].at(address).remain_req_count++;
  if (_cache_table[buffer_id].at(address).valid) {
    _cache_table[buffer_id].at(address).valid = false;
    spdlog::trace("MAKE valid {} {}F", buffer_id, address);
  }
}

void Sram::print_all(int buffer_id) {
  for (auto& [key, val] : _cache_table[buffer_id]) {
    spdlog::info("0x{:x} : {} B", key, val.size * _data_width);
  }
}