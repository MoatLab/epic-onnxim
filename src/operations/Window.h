#pragma once

#include "../Common.h"

// ONNX spatial attributes are [H, W] and [top, left, bottom, right].
struct Window {
  std::vector<uint32_t> kernel, strides{1, 1}, dilations{1, 1}, pads{0, 0, 0, 0};

  explicit Window(const onnx::NodeProto& node, const std::string& prefix = "") {
    for (const auto& attr : node.attribute()) {
      const auto& key = attr.name();
      std::vector<uint32_t>* values = nullptr;
      if (key == prefix + "kernel_shape") values = &kernel;
      else if (key == prefix + "strides") values = &strides;
      else if (key == prefix + "dilations") values = &dilations;
      else if (key == prefix + "pads") values = &pads;
      else if ((key == prefix + "auto_pad" && attr.s() != "NOTSET") ||
               ((key == prefix + "ceil_mode" || key == prefix + "storage_order") && attr.i()))
        throw std::invalid_argument(node.op_type() + ": unsupported " + key);
      else continue;
      if (attr.ints_size() != (values == &pads ? 4 : 2))
        throw std::invalid_argument("expected 2-D " + key);
      for (auto value : attr.ints())
        if (value < (values == &pads ? 0 : 1) || value > UINT32_MAX)
          throw std::invalid_argument("invalid " + key);
      values->assign(attr.ints().begin(), attr.ints().end());
    }
  }

  std::vector<uint32_t> output(std::vector<uint32_t> shape, int height) const {
    if (shape.size() != 4 || kernel.size() != 2)
      throw std::invalid_argument("expected a 4-D tensor and a 2-D kernel");
    for (int i = 0; i < 2; ++i) {
      auto& size = shape[height + i];
      if (!size || !kernel[i]) throw std::invalid_argument("empty spatial axis");
      uint64_t padded = uint64_t(size) + pads[i] + pads[i + 2];
      uint64_t span = uint64_t(dilations[i]) * (kernel[i] - 1) + 1;
      if (span > padded || (padded - span) / strides[i] >= UINT32_MAX)
        throw std::invalid_argument("invalid spatial output extent");
      size = (padded - span) / strides[i] + 1;
    }
    return shape;
  }
};
