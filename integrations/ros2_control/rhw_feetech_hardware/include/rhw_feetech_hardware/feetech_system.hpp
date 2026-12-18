// SPDX-License-Identifier: Apache-2.0
// ros2_control SystemInterface for a Feetech STS serial bus (the rhw robots' servos).
// STATUS: UNVERIFIED on hardware. Tested only against the rhw bus emulator over a pseudo-terminal.
#pragma once

#include <string>
#include <vector>

#include "hardware_interface/system_interface.hpp"
#include "rhw_feetech_hardware/protocol.hpp"
#include "rhw_feetech_hardware/serial_port.hpp"

namespace rhw_feetech
{
class FeetechSystem : public hardware_interface::SystemInterface
{
public:
  using CallbackReturn = hardware_interface::CallbackReturn;

  CallbackReturn on_init(const hardware_interface::HardwareComponentInterfaceParams & params) override;
  CallbackReturn on_configure(const rclcpp_lifecycle::State & previous_state) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State & previous_state) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State & previous_state) override;
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State & previous_state) override;
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State & previous_state) override;
  CallbackReturn on_error(const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::return_type read(const rclcpp::Time & time, const rclcpp::Duration & period) override;
  hardware_interface::return_type write(const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  struct Joint
  {
    std::string name;
    std::string command;
    bool wheel = false;
    double speed = 0.0;
    JointMap map;
    Clamp clamp;
    double position = 0.0;
    double last_goal = 0.0;
  };

  bool configure_wheel(int id);
  bool read_feedback(std::vector<double> & out);
  bool read_voltage(int id, double & volts);
  void stop();
  void set_torque(bool enable);

  std::vector<Joint> joints_;
  SerialPort port_;
  std::string device_;
  int baudrate_ = 1000000;
  int timeout_ms_ = 20;
  bool torque_allowed_ = false;  // enable_torque and the operator's acknowledgement
  bool torque_on_ = false;
  double torque_limit_ = 0.6;
  double max_goal_rate_ = 7.5;  // rad/s for positions, rad/s^2 for wheels
  double max_speed_step_ = 0.15;  // rad/s per wheel command
  double limit_margin_ = 0.1;
  double start_min_v_ = 0.0, walk_min_v_ = 0.0, servo_max_v_ = 1e9, max_spread_v_ = 0.5;
  int low_reads_needed_ = 3, read_voltage_every_ = 25;
  int low_reads_ = 0;
  long cycle_ = 0;
};

}  // namespace rhw_feetech
