// SPDX-License-Identifier: Apache-2.0
// Feetech STS/SMS serial-bus protocol and the joint-level safety clamps, without ROS.
//
// A C++ port of src/rhw/drivers/feetech.py: the same packets, the same tick conversion (round half to even,
// like Python's round()), the same clamps. tests/test_ros2_control.py compares the two byte for byte.
// STATUS: UNVERIFIED on hardware.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>

namespace rhw_feetech
{
using Bytes = std::vector<uint8_t>;

constexpr uint8_t PING = 0x01, READ = 0x02, WRITE = 0x03, SYNC_WRITE = 0x83;
constexpr uint8_t BROADCAST_ID = 0xFE;
constexpr uint8_t ADDR_MODE = 33, MODE_WHEEL = 1;
constexpr uint8_t ADDR_GOAL_SPEED = 46, ADDR_PRESENT_SPEED = 58;
constexpr int SPEED_MAX_STEPS = 3400;
constexpr uint8_t ADDR_TORQUE_ENABLE = 40;
constexpr uint8_t ADDR_GOAL_POSITION = 42;
constexpr uint8_t ADDR_TORQUE_LIMIT = 48;
constexpr uint8_t ADDR_PRESENT_POSITION = 56;
constexpr uint8_t ADDR_PRESENT_VOLTAGE = 62;  // 1 byte, 0.1 V per unit
constexpr double VOLT_PER_UNIT = 0.1;
constexpr int TICKS_PER_REV = 4096;
constexpr int CENTER_TICK = 2048;

inline uint8_t checksum(const Bytes & body, size_t begin = 0, size_t end = SIZE_MAX)
{
  unsigned s = 0;
  for (size_t i = begin; i < std::min(end, body.size()); ++i) {
    s += body[i];
  }
  return static_cast<uint8_t>(~s & 0xFF);
}

inline Bytes packet(int id, uint8_t instr, const Bytes & params = {})
{
  if (id < 0 || id > 0xFE) {
    throw std::invalid_argument("servo id out of range");
  }
  Bytes body{static_cast<uint8_t>(id), static_cast<uint8_t>(params.size() + 2), instr};
  body.insert(body.end(), params.begin(), params.end());
  Bytes out{0xFF, 0xFF};
  out.insert(out.end(), body.begin(), body.end());
  out.push_back(checksum(body));
  return out;
}

inline Bytes u16(int v)
{
  if (v < 0 || v > 0xFFFF) {
    throw std::invalid_argument("u16 out of range");
  }
  return {static_cast<uint8_t>(v & 0xFF), static_cast<uint8_t>((v >> 8) & 0xFF)};
}

inline Bytes sm16(int v)
{
  if (v < -0x7FFF || v > 0x7FFF) {
    throw std::invalid_argument("sm16 out of range");
  }
  return u16(v < 0 ? (-v | 0x8000) : v);
}

inline int from_sm16(uint16_t raw)
{
  return raw & 0x8000 ? -(raw & 0x7FFF) : raw;
}

// values: id -> payload (each data_len bytes), written in ascending id order like the Python driver
inline Bytes sync_write(uint8_t addr, uint8_t data_len, const std::map<int, Bytes> & values)
{
  Bytes params{addr, data_len};
  for (const auto & [id, payload] : values) {
    if (payload.size() != data_len) {
      throw std::invalid_argument("payload length mismatch");
    }
    params.push_back(static_cast<uint8_t>(id));
    params.insert(params.end(), payload.begin(), payload.end());
  }
  return packet(BROADCAST_ID, SYNC_WRITE, params);
}

struct Status
{
  int id;
  int error;
  Bytes params;
};

// Parse a status packet; std::nullopt if there is none, it is truncated or its checksum is wrong.
inline std::optional<Status> parse_status(const Bytes & data)
{
  for (size_t i = 0; i + 1 < data.size(); ++i) {
    if (data[i] != 0xFF || data[i + 1] != 0xFF) {
      continue;
    }
    if (data.size() < i + 6) {
      return std::nullopt;
    }
    const size_t length = data[i + 3];
    const size_t end = i + 4 + length;
    if (data.size() < end) {
      return std::nullopt;
    }
    if (checksum(data, i + 2, end - 1) != data[end - 1]) {
      return std::nullopt;
    }
    return Status{data[i + 2], data[i + 4], Bytes(data.begin() + i + 5, data.begin() + end - 1)};
  }
  return std::nullopt;
}

struct JointMap
{
  int id = 0;
  int sign = 1;
  double offset = 0.0;  // model angle (rad) at CENTER_TICK

  int to_steps(double w) const
  {
    const double steps = std::nearbyint(sign * w * TICKS_PER_REV / (2 * M_PI));
    return static_cast<int>(std::clamp<double>(steps, -SPEED_MAX_STEPS, SPEED_MAX_STEPS));
  }

  double from_steps(int steps) const
  {
    return sign * steps * 2 * M_PI / TICKS_PER_REV;
  }

  int to_ticks(double q) const
  {
    const double t = CENTER_TICK + sign * (q - offset) * TICKS_PER_REV / (2 * M_PI);
    const double r = std::nearbyint(t);  // round half to even (default rounding mode), as Python round()
    return static_cast<int>(std::clamp(r, 0.0, static_cast<double>(TICKS_PER_REV - 1)));
  }

  double from_ticks(int ticks) const
  {
    return offset + sign * (ticks - CENTER_TICK) * 2 * M_PI / TICKS_PER_REV;
  }
};

// Joint limits and a rate limit on the goal, relative to the last goal sent (seeded from a reading).
struct Clamp
{
  double lower, upper;

  double apply(double q, double last, double max_step) const
  {
    q = std::clamp(q, lower, upper);
    return std::clamp(q, last - max_step, last + max_step);
  }
};

}  // namespace rhw_feetech
