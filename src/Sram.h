#pragma once
#include <unordered_map>
#include "Common.h"

class Sram {
 public:
  Sram(SimulationConfig config, const cycle_type& core_cycle, bool accum, uint32_t core_id);

  bool check_hit(addr_type address, int buffer_id);
  bool check_allocated(addr_type address, int buffer_id);

  void cycle();
  void flush(int buffer_id);
  int prefetch(addr_type address, int buffer_id, size_t allocated_size, size_t count);
  void count_up(addr_type, int buffer_id);
  void fill(addr_type address, int buffer_id);
  void print_all(int buffer_id);
 private:
  struct SramEntry {
    bool valid;
    addr_type address;
    size_t size;
    size_t remain_req_count;
    cycle_type timestamp;
  };

  int _data_width;
  bool _accum;

  const cycle_type& _core_cycle;

  std::unordered_map<addr_type, SramEntry> _cache_table[2];
};
