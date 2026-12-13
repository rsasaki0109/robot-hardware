// SPDX-License-Identifier: Apache-2.0
// STATUS: UNVERIFIED on hardware. See ../README.md for the safety rules this plugin enforces.
#include "rhw_feetech_hardware/feetech_system.hpp"

#include <cmath>
#include <limits>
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

  for (const auto & j : info_.joints) {
    if (j.command_interfaces.size() != 1 || j.command_interfaces[0].name != hardware_interface::HW_IF_POSITION) {
      RCLCPP_FATAL(get_logger(), "joint %s: exactly one 'position' command interface", j.name.c_str());
      return CallbackReturn::ERROR;
    }
    const auto & ci = j.command_interfaces[0];
    if (ci.min.empty() || ci.max.empty()) {
      RCLCPP_FATAL(get_logger(), "joint %s: the position command needs min and max (joint limits)", j.name.c_str());
      return CallbackReturn::ERROR;
    }
    Joint jt;
    jt.name = j.name;
    try {
      jt.map.id = std::stoi(j.parameters.at("id"));
      jt.map.sign = std::stoi(param(j.parameters, "sign", "1"));
      jt.map.offset = std::stod(param(j.parameters, "offset", "0"));
      jt.clamp = Clamp{std::stod(ci.min), std::stod(ci.max)};
    } catch (const std::exception & e) {
      RCLCPP_FATAL(get_logger(), "joint %s: needs an 'id' parameter (%s)", j.name.c_str(), e.what());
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
    if (!st || st->id != j.map.id) {
      RCLCPP_ERROR(get_logger(), "servo %d (%s) does not answer", j.map.id, j.name.c_str());
      port_.close();
      return CallbackReturn::FAILURE;
    }
  }
  return CallbackReturn::SUCCESS;
}

bool FeetechSystem::read_positions(std::vector<double> & out)
{
  out.resize(joints_.size());
  for (size_t i = 0; i < joints_.size(); ++i) {
    const auto & j = joints_[i];
    auto st = parse_status(port_.txrx(packet(j.map.id, READ, {ADDR_PRESENT_POSITION, 2}), 8, timeout_ms_));
    if (!st || st->id != j.map.id || st->params.size() != 2) {
      RCLCPP_ERROR(get_logger(), "bad position reply from servo %d (%s)", j.map.id, j.name.c_str());
      return false;
    }
    out[i] = j.map.from_ticks(st->params[0] | (st->params[1] << 8));
  }
  return true;
}

bool FeetechSystem::read_voltage(int id, double & volts)
{
  auto st = parse_status(port_.txrx(packet(id, READ, {ADDR_PRESENT_VOLTAGE, 1}), 7, timeout_ms_));
  if (!st || st->id != id || st->params.size() != 1) {
    RCLCPP_ERROR(get_logger(), "bad voltage reply from servo %d", id);
    return false;
  }
  volts = std::round(st->params[0] * VOLT_PER_UNIT * 10.0) / 10.0;
  return true;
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

hardware_interface::CallbackReturn FeetechSystem::on_activate(const rclcpp_lifecycle::State &)
{
  std::vector<double> q;
  if (!read_positions(q)) {
    return CallbackReturn::FAILURE;
  }
  for (size_t i = 0; i < joints_.size(); ++i) {
    auto & j = joints_[i];
    if (q[i] < j.clamp.lower - limit_margin_ || q[i] > j.clamp.upper + limit_margin_) {
      RCLCPP_ERROR(
        get_logger(), "%s reads %.3f rad, outside its range [%.3f, %.3f]: wrong offset? (rhw hw calibrate)",
        j.name.c_str(), q[i], j.clamp.lower, j.clamp.upper);
      return CallbackReturn::FAILURE;
    }
    j.position = j.last_goal = q[i];
    set_state(j.name + "/" + hardware_interface::HW_IF_POSITION, q[i]);
    set_state(j.name + "/" + hardware_interface::HW_IF_VELOCITY, 0.0);
    set_command(j.name + "/" + hardware_interface::HW_IF_POSITION, q[i]);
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
    set_torque(true);
    RCLCPP_WARN(get_logger(), "torque ENABLED (limit %.2f), holding the current pose", torque_limit_);
  } else {
    RCLCPP_WARN(get_logger(), "read-only: torque stays off and position commands are ignored");
  }
  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn FeetechSystem::on_deactivate(const rclcpp_lifecycle::State &)
{
  set_torque(false);
  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn FeetechSystem::on_cleanup(const rclcpp_lifecycle::State &)
{
  set_torque(false);
  port_.close();
  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn FeetechSystem::on_shutdown(const rclcpp_lifecycle::State &)
{
  set_torque(false);
  port_.close();
  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn FeetechSystem::on_error(const rclcpp_lifecycle::State &)
{
  try {
    set_torque(false);
  } catch (const std::exception &) {
  }
  port_.close();
  RCLCPP_ERROR(get_logger(), "error: torque disabled");
  return CallbackReturn::SUCCESS;
}

hardware_interface::return_type FeetechSystem::read(const rclcpp::Time &, const rclcpp::Duration & period)
{
  std::vector<double> q;
  try {
    if (!read_positions(q)) {
      return hardware_interface::return_type::ERROR;
    }
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "%s", e.what());
    return hardware_interface::return_type::ERROR;
  }
  const double dt = period.seconds();
  for (size_t i = 0; i < joints_.size(); ++i) {
    auto & j = joints_[i];
    const double v = dt > 0 ? (q[i] - j.position) / dt : 0.0;
    j.position = q[i];
    set_state(j.name + "/" + hardware_interface::HW_IF_POSITION, q[i]);
    set_state(j.name + "/" + hardware_interface::HW_IF_VELOCITY, v);
  }
  // battery through the servos' voltage register, one servo every read_voltage_every_ cycles (rotating)
  if (cycle_ % read_voltage_every_ == 0 && walk_min_v_ > 0) {
    const auto & j = joints_[(cycle_ / read_voltage_every_) % joints_.size()];
    double v;
    if (!read_voltage(j.map.id, v)) {
      return hardware_interface::return_type::ERROR;
    }
    low_reads_ = v < walk_min_v_ ? low_reads_ + 1 : 0;
    if (low_reads_ >= low_reads_needed_) {
      RCLCPP_ERROR(get_logger(), "battery %.1f V < %.1f V: stopping", v, walk_min_v_);
      set_torque(false);
      return hardware_interface::return_type::ERROR;
    }
  }
  ++cycle_;
  return hardware_interface::return_type::OK;
}

hardware_interface::return_type FeetechSystem::write(const rclcpp::Time &, const rclcpp::Duration & period)
{
  if (!torque_on_) {
    return hardware_interface::return_type::OK;
  }
  const double max_step = max_goal_rate_ * std::max(period.seconds(), 0.0);
  std::map<int, Bytes> goals;
  for (auto & j : joints_) {
    double cmd = get_command<double>(j.name + "/" + hardware_interface::HW_IF_POSITION);
    if (!std::isfinite(cmd)) {
      cmd = j.last_goal;
    }
    j.last_goal = j.clamp.apply(cmd, j.last_goal, max_step);
    goals[j.map.id] = u16(j.map.to_ticks(j.last_goal));
  }
  try {
    port_.write(sync_write(ADDR_GOAL_POSITION, 2, goals));
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "%s", e.what());
    return hardware_interface::return_type::ERROR;
  }
  return hardware_interface::return_type::OK;
}

}  // namespace rhw_feetech

PLUGINLIB_EXPORT_CLASS(rhw_feetech::FeetechSystem, hardware_interface::SystemInterface)
