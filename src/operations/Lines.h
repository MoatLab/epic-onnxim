#pragma once

#include "../Common.h"
#include <algorithm>

// One DRAM instruction touches each line once, in ascending address order.
// Offsets and strides are in elements, the returned addresses are in bytes.
class Lines {
 public:
  Lines(const SimulationConfig& config, addr_type base)
      : _base(base), _bytes(config.dram_req_size), _elements(_bytes / config.precision) {}

  void add(uint64_t offset, uint64_t count, uint64_t stride = 1) {
    if (!count) return;
    if (stride <= _elements) {
      uint64_t last = (offset + (count - 1) * stride) / _elements;
      for (uint64_t i = offset / _elements; i <= last; ++i)
        _lines.push_back(_base + i * _bytes);
    } else {
      for (uint64_t i = 0; i < count; ++i)
        _lines.push_back(_base + (offset + i * stride) / _elements * _bytes);
    }
  }

  bool empty() const { return _lines.empty(); }

  std::unique_ptr<Instruction> transfer(Opcode op, addr_type sp, uint32_t operand) {
    if (!std::is_sorted(_lines.begin(), _lines.end())) std::sort(_lines.begin(), _lines.end());
    _lines.erase(std::unique(_lines.begin(), _lines.end()), _lines.end());
    return std::make_unique<Instruction>(Instruction{
        .opcode = op, .dest_addr = sp, .size = (uint32_t)_lines.size(),
        .src_addrs = std::move(_lines), .operand_id = operand});
  }

 private:
  addr_type _base;
  uint32_t _bytes, _elements;
  std::vector<addr_type> _lines;
};
