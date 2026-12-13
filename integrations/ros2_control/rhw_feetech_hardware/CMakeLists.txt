# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(rhw_feetech_hardware LANGUAGES CXX)

if(CMAKE_CXX_COMPILER_ID MATCHES "(GNU|Clang)")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(DEPS hardware_interface pluginlib rclcpp rclcpp_lifecycle)
find_package(ament_cmake REQUIRED)
foreach(dep IN ITEMS ${DEPS})
  find_package(${dep} REQUIRED)
endforeach()

add_library(rhw_feetech_hardware SHARED src/feetech_system.cpp)
target_compile_features(rhw_feetech_hardware PUBLIC cxx_std_17)
target_include_directories(rhw_feetech_hardware PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/rhw_feetech_hardware>)
ament_target_dependencies(rhw_feetech_hardware PUBLIC ${DEPS})
pluginlib_export_plugin_description_file(hardware_interface rhw_feetech_hardware.xml)

add_executable(protocol_vectors test/protocol_vectors.cpp)
target_include_directories(protocol_vectors PRIVATE include)

install(DIRECTORY include/ DESTINATION include/rhw_feetech_hardware)
install(TARGETS rhw_feetech_hardware EXPORT export_rhw_feetech_hardware
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS protocol_vectors DESTINATION lib/${PROJECT_NAME})

ament_export_targets(export_rhw_feetech_hardware HAS_LIBRARY_TARGET)
ament_export_dependencies(${DEPS})
ament_package()
