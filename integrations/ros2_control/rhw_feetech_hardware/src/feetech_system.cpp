// SPDX-License-Identifier: Apache-2.0
// STATUS: UNVERIFIED on hardware. See ../README.md for the safety rules this plugin enforces.
#include "rhw_feetech_hardware/feetech_system.hpp"

#include <cmath>
#include <set>
#include <string>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"

namespace rhw_feetech
{
namespace
{
std::string param(
  const std::unordered_map<std::string, std::string> & p, const std::string & key, const std::string & def)
{
  auto it = p.find(key);
  return it == p.end() ? def : it->second;
}

bool truthy(const std::string & s) { return s == "true" || s == "True" || s == "1"; }
}  // namespace

hardware_interface::CallbackReturn FeetechSystem::on_init(
  const hardware_interface::HardwareComponentInterfaceParams & params)
{
  if (SystemInterface::on_init(params) != CallbackReturn::SUCCESS) {
    return CallbackReturn::ERROR;
  }
  const auto & hp = info_.hardware_parameters;
  try {
    device_ = param(hp, "port", "");
    baudrate_ = std::stoi(param(hp, "baudrate", "1000000"));
    timeout_ms_ = std::stoi(param(hp, "timeout_ms", "20"));
    torque_limit_ = std::clamp(std::stod(param(hp, "torque_limit", "0.6")), 0.0, 1.0);
    max_goal_rate_ = std::stod(param(hp, "max_goal_rate", "7.5"));
    max_speed_step_ = std::stod(param(hp, "max_speed_step", "0.15"));
    if (!(max_speed_step_ > 0 && std::isfinite(max_speed_step_) &&
          max_goal_rate_ > 0 && std::isfinite(max_goal_rate_))) {
      throw std::invalid_argument("invalid rate limit");
    }
    limit_margin_ = std::stod(param(hp, "limit_margin", "0.1"));
    start_min_v_ = std::stod(param(hp, "battery_start_min_v", "0"));
    walk_min_v_ = std::stod(param(hp, "battery_walk_min_v", "0"));
    servo_max_v_ = std::stod(param(hp, "servo_max_v", "1e9"));
    max_spread_v_ = std::stod(param(hp, "battery_max_spread_v", "0.5"));
    low_reads_needed_ = std::stoi(param(hp, "battery_low_reads", "3"));
    read_voltage_every_ = std::max(1, std::stoi(param(hp, "battery_read_every", "25")));
  } catch (const std::exception & e) {
    RCLCPP_FATAL(get_logger(), "bad hardware parameter: %s", e.what());
    return CallbackReturn::ERROR;
  }
  if (device_.empty()) {
    RCLCPP_FATAL(get_logger(), "hardware parameter 'port' is required");
    return CallbackReturn::ERROR;
  }
  const bool want_torque = truthy(param(hp, "enable_torque", "false"));
  const bool ack = truthy(param(hp, "i_understand_this_moves_hardware", "false"));
  if (want_torque && !ack) {
    RCLCPP_FATAL(
      get_logger(),
      "enable_torque is set without i_understand_this_moves_hardware: refusing. This plugin is UNVERIFIED "
      "on hardware; a person must be present with the power switch in reach.");
    return CallbackReturn::ERROR;
  }
  torque_allowed_ = want_torque && ack;

  std::set<int> ids;
  for (const auto & j : info_.joints) {
    const auto limit = hp.find("wheel_limit." + j.name);
    const bool wheel = limit != hp.end();
    const auto interface = wheel ? hardware_interface::HW_IF_VELOCITY : hardware_interface::HW_IF_POSITION;
    if (j.command_interfaces.size() != 1 || j.command_interfaces[0].name != interface) {
      RCLCPP_FATAL(get_logger(), "joint %s: expected one %s command interface", j.name.c_str(), interface);
      return CallbackReturn::ERROR;
    }
    const auto & ci = j.command_interfaces[0];
    if (ci.min.empty() || ci.max.empty()) {
      RCLCPP_FATAL(get_logger(), "joint %s: the command needs min and max (joint limits)", j.name.c_str());
      return CallbackReturn::ERROR;
    }
    Joint jt;
    jt.name = j.name;
    jt.wheel = wheel;
    jt.command = j.name + "/" + interface;
    try {
      jt.map.id = std::stoi(j.parameters.at("id"));
      jt.map.sign = std::stoi(param(j.parameters, "sign", "1"));
      jt.map.offset = std::stod(param(j.parameters, "offset", "0"));
      if (jt.map.id < 0 || jt.map.id >= BROADCAST_ID || !ids.insert(jt.map.id).second) {
        throw std::invalid_argument("invalid or duplicate servo id");
      }
      jt.clamp = Clamp{std::stod(ci.min), std::stod(ci.max)};
      if (wheel) {
        const double vmax = std::stod(limit->second);
        if (!std::isfinite(vmax) || vmax <= 0 || !(jt.clamp.lower < 0 && jt.clamp.upper > 0)) {
          throw std::invalid_argument("invalid wheel speed limits");
        }
        jt.clamp.lower = std::max(jt.clamp.lower, -vmax);
        jt.clamp.upper = std::min(jt.clamp.upper, vmax);
      }
    } catch (const std::exception & e) {
      RCLCPP_FATAL(get_logger(), "joint %s: invalid parameters (%s)", j.name.c_str(), e.what());
      return CallbackReturn::ERROR;
    }
    if (jt.map.sign != 1 && jt.map.sign != -1) {
      RCLCPP_FATAL(get_logger(), "joint %s: sign must be 1 or -1", j.name.c_str());
      return CallbackReturn::ERROR;
    }
    joints_.push_back(jt);
  }
  RCLCPP_WARN(
    get_logger(), "rhw Feetech bus on %s (%zu joints): UNVERIFIED on hardware, torque %s", device_.c_str(),
    joints_.size(), torque_allowed_ ? "ALLOWED" : "never enabled (read-only)");
  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn FeetechSystem::on_configure(const rclcpp_lifecycle::State &)
{
  try {
    port_.open(device_, baudrate_);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "%s", e.what());
    return CallbackReturn::FAILURE;
  }
  for (const auto & j : joints_) {
    auto st = parse_status(port_.txrx(packet(j.map.id, PING), 6, timeout_ms_));
    if (!st || st->error || st->id != j.map.id) {
      RCLCPP_ERROR(get_logger(), "servo %d (%s) does not answer", j.map.id, j.name.c_str());
      port_.close();
      return CallbackReturn::FAILURE;
    }
  }
  return CallbackReturn::SUCCESS;
}

bool FeetechSystem::read_feedback(std::vector<double> & out)
{
  out.resize(joints_.size());
  for (size_t i = 0; i < joints_.size(); ++i) {
    auto & j = joints_[i];
    auto st = parse_status(port_.txrx(packet(j.map.id, READ, {ADDR_PRESENT_POSITION, 2}), 8, timeout_ms_));
    if (!st || st->error || st->id != j.map.id || st->params.size() != 2) {
      RCLCPP_ERROR(get_logger(), "bad position reply from servo %d (%s)", j.map.id, j.name.c_str());
      return false;
    }
    out[i] = j.map.from_ticks(st->params[0] | (st->params[1] << 8));
    if (j.wheel) {
      auto speed = parse_status(port_.txrx(packet(j.map.id, READ, {ADDR_PRESENT_SPEED, 2}), 8, timeout_ms_));
      if (!speed || speed->error || speed->id != j.map.id || speed->params.size() != 2) {
        RCLCPP_ERROR(get_logger(), "bad speed reply from servo %d", j.map.id);
        return false;
      }
      j.speed = j.map.from_steps(from_sm16(speed->params[0] | (speed->params[1] << 8)));
    }
  }
  return true;
}

bool FeetechSystem::read_voltage(int id, double & volts)
{
  auto st = parse_status(port_.txrx(packet(id, READ, {ADDR_PRESENT_VOLTAGE, 1}), 7, timeout_ms_));
  if (!st || st->error || st->id != id || st->params.size() != 1) {
    RCLCPP_ERROR(get_logger(), "bad voltage reply from servo %d", id);
    return false;
  }
  volts = std::round(st->params[0] * VOLT_PER_UNIT * 10.0) / 10.0;
  return true;
}

bool FeetechSystem::configure_wheel(int id)
{
  auto request = [&](uint8_t instruction, const Bytes & params, size_t size) {
    auto st = parse_status(port_.txrx(packet(id, instruction, params), 6 + size, timeout_ms_));
    if (!st || st->error || st->id != id || st->params.size() != size) {
      throw std::runtime_error("bad wheel reply from servo " + std::to_string(id));
    }
    return st->params;
  };
  request(WRITE, {ADDR_GOAL_SPEED, 0, 0}, 0);
  if (request(READ, {ADDR_MODE, 1}, 1)[0] != MODE_WHEEL) {
    request(WRITE, {ADDR_MODE, MODE_WHEEL}, 0);
  }
  return request(READ, {ADDR_MODE, 1}, 1)[0] == MODE_WHEEL;
}

void FeetechSystem::set_torque(bool enable)
{
  if (!port_.is_open()) {
    return;
  }
  std::map<int, Bytes> on, lim;
  for (const auto & j : joints_) {
    on[j.map.id] = {static_cast<uint8_t>(enable)};
    lim[j.map.id] = u16(static_cast<int>(torque_limit_ * 1000));
  }
  if (enable) {
    port_.write(sync_write(ADDR_TORQUE_LIMIT, 2, lim));
  }
  port_.write(sync_write(ADDR_TORQUE_ENABLE, 1, on));
  torque_on_ = enable;
}

void FeetechSystem::stop()
{
  if (!torque_allowed_ || !port_.is_open()) {
    return;
  }
  torque_on_ = false;
  std::map<int, Bytes> zeros;
  for (const auto & j : joints_) {
    if (j.wheel) {
      zeros[j.map.id] = sm16(0);
    }
  }
  try {
    if (!zeros.empty()) {
      port_.write(sync_write(ADDR_GOAL_SPEED, 2, zeros));
    }
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "wheel stop failed: %s", e.what());
  }
  try {
    set_torque(false);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "torque off failed: %s", e.what());
  }
}

hardware_interface::CallbackReturn FeetechSystem::on_activate(const rclcpp_lifecycle::State &)
try {
  std::vector<double> q;
  if (!read_feedback(q)) {
    return CallbackReturn::FAILURE;
  }
  for (size_t i = 0; i < joints_.size(); ++i) {
    auto & j = joints_[i];
    if (!j.wheel && (q[i] < j.clamp.lower - limit_margin_ || q[i] > j.clamp.upper + limit_margin_)) {
      RCLCPP_ERROR(
        get_logger(), "%s reads %.3f rad, outside its range [%.3f, %.3f]: wrong offset? (rhw hw calibrate)",
        j.name.c_str(), q[i], j.clamp.lower, j.clamp.upper);
      return CallbackReturn::FAILURE;
    }
    j.position = q[i];
    j.last_goal = j.wheel ? 0.0 : q[i];
    set_state(j.name + "/" + hardware_interface::HW_IF_POSITION, q[i]);
    set_state(j.name + "/" + hardware_interface::HW_IF_VELOCITY, j.speed);
    set_command(j.command, j.last_goal);
  }
  double lo = 1e9, hi = -1e9;
  for (const auto & j : joints_) {
    double v;
    if (!read_voltage(j.map.id, v)) {
      return CallbackReturn::FAILURE;
    }
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  if (hi - lo > max_spread_v_) {
    RCLCPP_ERROR(get_logger(), "servo voltages disagree (%.1f..%.1f V): check the power wiring", lo, hi);
    return CallbackReturn::FAILURE;
  }
  if (lo < start_min_v_ || hi > servo_max_v_) {
    RCLCPP_ERROR(
      get_logger(), "battery %.1f..%.1f V outside [%.1f, %.1f] V: charge it / check the rail", lo, hi,
      start_min_v_, servo_max_v_);
    return CallbackReturn::FAILURE;
  }
  low_reads_ = 0;
  cycle_ = 0;
  if (torque_allowed_) {
    for (const auto & j : joints_) {
      if (j.wheel && !configure_wheel(j.map.id)) {
        throw std::runtime_error("wheel mode readback failed for " + j.name);
      }
    }
    set_torque(true);
    RCLCPP_WARN(get_logger(), "torque ENABLED (limit %.2f), initial goals: hold position or zero speed", torque_limit_);
  } else {
    RCLCPP_WARN(get_logger(), "read-only: torque stays off and commands are ignored");
  }
  return CallbackReturn::SUCCESS;
} catch (const std::exception & e) {
  RCLCPP_ERROR(get_logger(), "activation failed: %s", e.what());
  stop();
  return CallbackReturn::FAILURE;
}

hardware_interface::CallbackReturn FeetechSystem::on_deactivate(const rclcpp_lifecycle::State &)
{
  stop();
  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn FeetechSystem::on_cleanup(const rclcpp_lifecycle::State &)
{
  stop();
  port_.close();
  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn FeetechSystem::on_shutdown(const rclcpp_lifecycle::State &)
{
  stop();
  port_.close();
  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn FeetechSystem::on_error(const rclcpp_lifecycle::State &)
{
  stop();
  port_.close();
  RCLCPP_ERROR(get_logger(), "bus closed after error");
  return CallbackReturn::SUCCESS;
}

hardware_interface::return_type FeetechSystem::read(const rclcpp::Time &, const rclcpp::Duration & period)
try {
  std::vector<double> q;
  if (!read_feedback(q)) {
    stop();
    return hardware_interface::return_type::ERROR;
  }
  const double dt = period.seconds();
  for (size_t i = 0; i < joints_.size(); ++i) {
    auto & j = joints_[i];
    const double v = j.wheel ? j.speed : (dt > 0 ? (q[i] - j.position) / dt : 0.0);
    j.position = q[i];
    set_state(j.name + "/" + hardware_interface::HW_IF_POSITION, q[i]);
    set_state(j.name + "/" + hardware_interface::HW_IF_VELOCITY, v);
  }
  // battery through the servos' voltage register, one servo every read_voltage_every_ cycles (rotating)
  if (cycle_ % read_voltage_every_ == 0 && walk_min_v_ > 0) {
    const auto & j = joints_[(cycle_ / read_voltage_every_) % joints_.size()];
    double v;
    if (!read_voltage(j.map.id, v)) {
      stop();
      return hardware_interface::return_type::ERROR;
    }
    low_reads_ = v < walk_min_v_ ? low_reads_ + 1 : 0;
    if (low_reads_ >= low_reads_needed_) {
      RCLCPP_ERROR(get_logger(), "battery %.1f V < %.1f V: stopping", v, walk_min_v_);
      stop();
      return hardware_interface::return_type::ERROR;
    }
  }
  ++cycle_;
  return hardware_interface::return_type::OK;
} catch (const std::exception & e) {
  RCLCPP_ERROR(get_logger(), "%s", e.what());
  stop();
  return hardware_interface::return_type::ERROR;
}

hardware_interface::return_type FeetechSystem::write(const rclcpp::Time &, const rclcpp::Duration & period)
try {
  if (!torque_on_) {
    return hardware_interface::return_type::OK;
  }
  const double max_step = max_goal_rate_ * std::max(period.seconds(), 0.0);
  std::map<int, Bytes> goals, speeds;
  for (auto & j : joints_) {
    double cmd = get_command<double>(j.command);
    if (!std::isfinite(cmd)) {
      cmd = j.last_goal;
    }
    // A late update must not exceed the driver's per-command wheel limit.
    const double step = j.wheel ? std::min(max_speed_step_, max_step) : max_step;
    j.last_goal = j.clamp.apply(cmd, j.last_goal, step);
    if (j.wheel) {
      speeds[j.map.id] = sm16(j.map.to_steps(j.last_goal));
    } else {
      goals[j.map.id] = u16(j.map.to_ticks(j.last_goal));
    }
  }
  if (!goals.empty()) {
    port_.write(sync_write(ADDR_GOAL_POSITION, 2, goals));
  }
  if (!speeds.empty()) {
    port_.write(sync_write(ADDR_GOAL_SPEED, 2, speeds));
  }
  return hardware_interface::return_type::OK;
} catch (const std::exception & e) {
  RCLCPP_ERROR(get_logger(), "%s", e.what());
  stop();
  return hardware_interface::return_type::ERROR;
}

}  // namespace rhw_feetech

PLUGINLIB_EXPORT_CLASS(rhw_feetech::FeetechSystem, hardware_interface::SystemInterface)
