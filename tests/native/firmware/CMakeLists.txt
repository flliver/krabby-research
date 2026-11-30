cmake_minimum_required(VERSION 3.20)

project(krabby_firmware_native_tests LANGUAGES C CXX)

option(KRABBY_NATIVE_COVERAGE "Instrument native firmware tests for coverage" OFF)

include(CTest)
include(FetchContent)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(KRABBY_NATIVE_COVERAGE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_compile_options(-O0 -g --coverage)
        add_link_options(--coverage)
    else()
        message(FATAL_ERROR "Native coverage requires GCC or Clang")
    endif()
endif()

FetchContent_Declare(
    unity
    URL https://github.com/ThrowTheSwitch/Unity/archive/refs/tags/v2.6.1.tar.gz
    URL_HASH SHA256=b41a66d45a6b99758fb3202ace6178177014d52fc524bf1f72687d93e9867292
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
)
FetchContent_MakeAvailable(unity)

set(KRABBY_ARDUINO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/arduino")
set(KRABBY_OLED_SIM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/oled_sim/native")

add_subdirectory(
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/sim/host"
    "${CMAKE_CURRENT_BINARY_DIR}/krabby_sim_host"
)

# Test paths mirror firmware/arduino; target names use the basename.
function(add_firmware_native_test test_path)
    get_filename_component(test_name "${test_path}" NAME)
    add_executable("${test_name}" "${test_path}.cpp")
    target_include_directories("${test_name}" PRIVATE "${KRABBY_ARDUINO_DIR}")
    target_link_libraries("${test_name}" PRIVATE unity)
    if(MSVC)
        target_compile_options("${test_name}" PRIVATE /W4 /WX)
    else()
        target_compile_options("${test_name}" PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME "${test_name}" COMMAND "${test_name}")
endfunction()

set(KRABBY_FIRMWARE_NATIVE_TESTS
    fakes/wire/test_wire
    arduino/test_units
    arduino/test_actuator_manager
    arduino/test_actuator_fw3
    arduino/test_sketch_dispatch
    arduino/src/test_telemetry
    arduino/src/imu/test_imu_calibrator
    arduino/src/imu/test_imu_measurement
    arduino/src/imu/test_lsm6dso_adapter
    arduino/src/i2c/test_i2c_recovery
    arduino/src/display/test_display_frame_model
    arduino/src/display/test_display_renderer
    arduino/src/actuator/test_actuator_current_tracker
    arduino/src/actuator/test_actuator_status
    arduino/src/actuator/test_actuator_identity
    arduino/src/actuator/test_actuator_role_names
    arduino/src/actuator/test_joint_sensor
    arduino/test_board_pins
    arduino/test_host_arduino_shim
    arduino/test_host_eeprom
    arduino/test_host_serial
    arduino/test_host_i2c
    arduino/test_host_leader_imu
    arduino/test_host_leader_battery
    arduino/test_host_oled_wire
    arduino/test_host_nonfatal_sensor_init
    arduino/test_inter_board_serial
    arduino/test_host_board_role_election
    arduino/test_host_three_board_leader_relay
    arduino/test_host_single_leader_eighteen
    arduino/test_host_firmware_loop
    arduino/test_host_calibration_timeline
    arduino/test_host_hall_scale
    arduino/test_host_actuator_link
    arduino/src/actuator/test_actuator_pot_tracker
    arduino/src/actuator/test_calibration_end_detector
    arduino/src/actuator/test_leg_calibration
    arduino/src/actuator/test_robot_calibration
    arduino/src/actuator/test_calibration_command_dispatch
    arduino/src/controller/test_board_role
    arduino/src/controller/test_controller_freshness_tracker
    arduino/src/cli/test_power_calibration_command
    arduino/src/cli/test_actuator_calibration_command
    arduino/src/power_monitor/test_battery_telemetry
    arduino/src/power_monitor/test_ina228_adapter
    arduino/src/power_monitor/test_power_calibration
    arduino/src/power_monitor/test_power_monitor_constants
    arduino/src/telemetry/test_telemetry_poll
    arduino/test_eeprom_layout
    arduino/test_power_poll
)

# Require every discovered test to appear in the manifest.
foreach(test_path IN LISTS KRABBY_FIRMWARE_NATIVE_TESTS)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${test_path}.cpp")
        message(FATAL_ERROR
            "'${test_path}' is listed in KRABBY_FIRMWARE_NATIVE_TESTS but "
            "${test_path}.cpp does not exist. Add the file or drop the entry.")
    endif()
    add_firmware_native_test("${test_path}")
endforeach()

target_include_directories(test_actuator_manager PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/fakes")
target_include_directories(test_actuator_fw3 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/fakes")
target_link_libraries(test_host_arduino_shim PRIVATE krabby_sim_host)
target_link_libraries(test_host_eeprom PRIVATE krabby_sim_host krabby_firmware_actuator_host)
target_link_libraries(test_host_serial PRIVATE krabby_sim_host)
target_link_libraries(test_host_i2c PRIVATE krabby_sim_host)
target_include_directories(
    test_host_i2c
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/sim/host"
)
target_link_libraries(test_host_leader_imu PRIVATE krabby_sim_host)
target_include_directories(
    test_host_leader_imu
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/sim/host"
)
target_link_libraries(test_host_leader_battery PRIVATE krabby_sim_host)
target_include_directories(
    test_host_leader_battery
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/sim/host"
)
target_link_libraries(test_host_oled_wire PRIVATE krabby_host)
target_include_directories(
    test_host_oled_wire
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/sim/host"
)
target_link_libraries(test_host_nonfatal_sensor_init PRIVATE krabby_host)
target_include_directories(
    test_host_nonfatal_sensor_init
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/sim/host"
)
target_link_libraries(test_inter_board_serial PRIVATE krabby_sim_host)
target_link_libraries(test_host_board_role_election PRIVATE krabby_sim_host)
target_link_libraries(test_host_three_board_leader_relay PRIVATE krabby_host)
target_include_directories(
    test_host_three_board_leader_relay
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/sim/host"
)
target_link_libraries(test_host_single_leader_eighteen PRIVATE krabby_host)
target_include_directories(
    test_host_single_leader_eighteen
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/sim/host"
)
target_link_libraries(test_host_firmware_loop PRIVATE krabby_host)
target_include_directories(
    test_host_firmware_loop
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/sim/host"
)
target_link_libraries(test_host_calibration_timeline PRIVATE krabby_host)
target_include_directories(
    test_host_calibration_timeline
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../firmware/sim/host"
)
target_link_libraries(test_host_hall_scale PRIVATE krabby_sim_host)
target_link_libraries(test_host_actuator_link PRIVATE krabby_firmware_actuator_host)
if(NOT MSVC)
    target_compile_options(test_host_actuator_link PRIVATE -Wno-sign-compare)
endif()
# Legacy calibration compares Arduino int fields with size_t and a magic literal.
if(NOT MSVC)
    target_compile_options(test_actuator_manager PRIVATE -Wno-sign-compare)
    target_compile_options(test_actuator_fw3 PRIVATE -Wno-sign-compare)
    target_compile_options(test_host_eeprom PRIVATE -Wno-sign-compare)
endif()

file(GLOB_RECURSE discovered_test_sources CONFIGURE_DEPENDS
     RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "test_*.cpp")
foreach(discovered IN LISTS discovered_test_sources)
    string(REGEX REPLACE "\\.cpp$" "" discovered_path "${discovered}")
    if(NOT discovered_path IN_LIST KRABBY_FIRMWARE_NATIVE_TESTS)
        message(FATAL_ERROR
            "${discovered} is not in KRABBY_FIRMWARE_NATIVE_TESTS, so it would "
            "never build or run. Add '${discovered_path}' to the list.")
    endif()
endforeach()

target_sources(
    test_display_frame_model
    PRIVATE
        "${KRABBY_ARDUINO_DIR}/src/display/display_frame_model.cpp"
        "${KRABBY_ARDUINO_DIR}/src/telemetry.cpp"
)

target_sources(
    test_display_renderer
    PRIVATE
        "${KRABBY_ARDUINO_DIR}/src/display/display_frame_model.cpp"
        "${KRABBY_ARDUINO_DIR}/src/telemetry.cpp"
)
target_include_directories(test_display_renderer PRIVATE "${KRABBY_OLED_SIM_DIR}")

# Build the simulator's trace emitter with the test toolchain.
add_executable(oled_trace
    "${KRABBY_OLED_SIM_DIR}/oled_trace.cpp"
    "${KRABBY_ARDUINO_DIR}/src/display/display_frame_model.cpp"
    "${KRABBY_ARDUINO_DIR}/src/telemetry.cpp"
)
target_include_directories(oled_trace PRIVATE "${KRABBY_ARDUINO_DIR}" "${KRABBY_OLED_SIM_DIR}")
if(KRABBY_NATIVE_COVERAGE)
    set_target_properties(oled_trace PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()
if(MSVC)
    target_compile_options(oled_trace PRIVATE /W4 /WX)
else()
    target_compile_options(oled_trace PRIVATE -Wall -Wextra -Werror)
endif()

include(cmake/power_poll_characterization.cmake)
include(cmake/sketch_dispatch_characterization.cmake)

# The transport fake has no dependency on Unity or any device driver.
add_library(wire_native_support STATIC fakes/wire/Wire.cpp)
target_include_directories(wire_native_support PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/fakes/wire")
if(MSVC)
    target_compile_options(wire_native_support PRIVATE /W4 /WX)
else()
    target_compile_options(wire_native_support PRIVATE -Wall -Wextra -Werror)
endif()
target_link_libraries(test_wire PRIVATE wire_native_support)

include(cmake/sparkfun_libraries.cmake)

# Register-level device fakes that answer the real SparkFun drivers over the TwoWire fake.
add_library(ina228_native_device STATIC fakes/devices/ina228.cpp)
target_include_directories(ina228_native_device PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/fakes/devices")
target_link_libraries(ina228_native_device PUBLIC wire_native_support)
if(MSVC)
    target_compile_options(ina228_native_device PRIVATE /W4 /WX)
else()
    target_compile_options(ina228_native_device PRIVATE -Wall -Wextra -Werror)
endif()
target_link_libraries(test_ina228_adapter PRIVATE ina228_native_device sparkfun_ina2xx_native)
target_link_libraries(test_power_poll PRIVATE ina228_native_device sparkfun_ina2xx_native)

# fw3 item 12: LSM6DSO/LSM6DS3 adapter
target_include_directories(
    test_lsm6dso_adapter
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/fakes/imu" "${CMAKE_CURRENT_SOURCE_DIR}/fakes/wire"
)
target_link_libraries(test_lsm6dso_adapter PRIVATE wire_native_support)
