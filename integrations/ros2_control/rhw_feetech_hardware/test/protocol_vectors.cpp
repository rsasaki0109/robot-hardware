// SPDX-License-Identifier: Apache-2.0
// Prints protocol.hpp results for fixed inputs as JSON; tests/test_ros2_control.py compares them with
// src/rhw/drivers/feetech.py. Builds without ROS: g++ -std=c++17 -I include test/protocol_vectors.cpp
#include <cstdio>
#include <string>

#include "rhw_feetech_hardware/protocol.hpp"

using namespace rhw_feetech;

static std::string hex(const Bytes & b)
{
  std::string s;
  char buf[3];
  for (auto c : b) {
    std::snprintf(buf, sizeof buf, "%02x", c);
    s += buf;
  }
  return "\"" + s + "\"";
}

int main()
{
  std::printf("{\n");
  std::printf("\"ping\": %s,\n", hex(packet(1, PING)).c_str());
  std::printf("\"read_pos\": %s,\n", hex(packet(3, READ, {ADDR_PRESENT_POSITION, 2})).c_str());
  std::printf("\"read_volt\": %s,\n", hex(packet(12, READ, {ADDR_PRESENT_VOLTAGE, 1})).c_str());
  std::printf(
    "\"sync_goal\": %s,\n",
    hex(sync_write(ADDR_GOAL_POSITION, 2, {{2, u16(2100)}, {1, u16(2048)}, {3, u16(4095)}})).c_str());
  std::printf(
    "\"sync_torque\": %s,\n", hex(sync_write(ADDR_TORQUE_ENABLE, 1, {{1, {1}}, {2, {1}}})).c_str());
  std::printf("\"read_mode\": %s,\n", hex(packet(1, READ, {ADDR_MODE, 1})).c_str());
  std::printf("\"wheel_mode\": %s,\n", hex(packet(1, WRITE, {ADDR_MODE, MODE_WHEEL})).c_str());
  std::printf("\"read_speed\": %s,\n", hex(packet(2, READ, {ADDR_PRESENT_SPEED, 2})).c_str());
  std::printf("\"sync_speed\": %s,\n",
    hex(sync_write(ADDR_GOAL_SPEED, 2, {{2, sm16(-3400)}, {1, sm16(1234)}})).c_str());
  std::printf("\"speeds\": [");
  bool comma = false;
  for (int sign : {1, -1}) {
    JointMap j{1, sign, 0.3};
    for (double w : {0.0, 0.5 * 2 * M_PI / TICKS_PER_REV, -1.5 * 2 * M_PI / TICKS_PER_REV,
                     2.34, -2.34, 10.0, -10.0}) {
      int steps = j.to_steps(w);
      auto bytes = sm16(steps);
      int decoded = from_sm16(bytes[0] | (bytes[1] << 8));
      std::printf("%s[%d, %.17g, %d, %s, %.17g]", comma ? "," : "", sign, w, steps,
                  hex(bytes).c_str(), j.from_steps(decoded));
      comma = true;
    }
  }
  std::printf("],\n");
  // to_ticks: includes exact half ticks (2048 + k/2) where rounding mode matters
  const double qs[] = {0.0, 0.1, -0.1, 0.5 * 2 * M_PI / TICKS_PER_REV, 1.5 * 2 * M_PI / TICKS_PER_REV,
                       -2.5 * 2 * M_PI / TICKS_PER_REV, 3.2, -3.2, 1.234567};
  std::printf("\"to_ticks\": [");
  bool first = true;
  for (int sign : {1, -1}) {
    for (double off : {0.0, 0.3}) {
      for (double q : qs) {
        JointMap j{1, sign, off};
        std::printf("%s[%d, %.3f, %.17g, %d]", first ? "" : ", ", sign, off, q, j.to_ticks(q));
        first = false;
      }
    }
  }
  std::printf("],\n\"from_ticks\": [");
  first = true;
  for (int t : {0, 1000, 2048, 2049, 4095}) {
    JointMap j{1, -1, 0.3};
    std::printf("%s[%d, %.17g]", first ? "" : ", ", t, j.from_ticks(t));
    first = false;
  }
  std::printf("],\n");
  auto st = parse_status({0x00, 0xFF, 0xFF, 0x03, 0x04, 0x00, 0x34, 0x08, 0xBC});
  std::printf("\"status\": [%d, %d, %s],\n", st->id, st->error, hex(st->params).c_str());
  auto bad = parse_status({0xFF, 0xFF, 0x03, 0x04, 0x00, 0x34, 0x08, 0xBD});
  std::printf("\"bad_checksum_rejected\": %s,\n", bad ? "false" : "true");
  Clamp wheel{-4.7, 4.7};
  std::printf(
    "\"wheel_clamp\": [%.17g, %.17g, %.17g],\n", wheel.apply(8.0, 4.65, 0.15),
    wheel.apply(-8.0, -4.65, 0.15), wheel.apply(-3.0, 1.0, 0.15));
  Clamp c{-0.5, 0.8};
  std::printf(
    "\"clamp\": [%.17g, %.17g, %.17g]\n", c.apply(1.0, 0.75, 0.15), c.apply(1.0, 0.2, 0.15),
    c.apply(-2.0, -0.45, 0.15));
  std::printf("}\n");
  return 0;
}
