# fw3: compile the sketch's own serial dispatch (loop()'s
# `while (mainSerial->available())` block), handleCalibrationCommand and the
# helpers they call, verbatim, so a host test drives the keep-alive, a bare C
# and every other command letter through the code that runs on the boards
# (arduino.ino itself stays frozen). Same seam technique as
# power_poll_characterization.cmake; the regions join the sketch's 100 % gate.
set(KRABBY_SKETCH_DISPATCH_SKETCH "${KRABBY_ARDUINO_DIR}/arduino.ino" CACHE FILEPATH
    "Sketch source used by the sketch dispatch characterization test")
get_filename_component(sketch_dispatch_sketch "${KRABBY_SKETCH_DISPATCH_SKETCH}" ABSOLUTE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${sketch_dispatch_sketch}")
file(READ "${sketch_dispatch_sketch}" sketch_dispatch_source)
set(sketch_dispatch_generated "${CMAKE_CURRENT_BINARY_DIR}/sketch_dispatch_generated")
file(MAKE_DIRECTORY "${sketch_dispatch_generated}")

# Writes the text from start_marker (included) to end_marker (excluded) to
# output, with a #line so coverage and errors point at arduino.ino.
function(extract_sketch_dispatch_region output start_marker end_marker)
    string(FIND "${sketch_dispatch_source}" "${start_marker}" start)
    string(FIND "${sketch_dispatch_source}" "${end_marker}" end)
    if(start LESS 0 OR end LESS 0 OR end LESS_EQUAL start)
        message(FATAL_ERROR "Sketch dispatch seam moved: ${start_marker}")
    endif()
    foreach(marker IN ITEMS "${start_marker}" "${end_marker}")
        string(FIND "${sketch_dispatch_source}" "${marker}" position)
        string(LENGTH "${marker}" marker_length)
        math(EXPR after_marker "${position} + ${marker_length}")
        string(SUBSTRING "${sketch_dispatch_source}" ${after_marker} -1 remaining)
        string(FIND "${remaining}" "${marker}" duplicate)
        if(NOT duplicate EQUAL -1)
            message(FATAL_ERROR "Ambiguous sketch dispatch seam: ${marker}")
        endif()
    endforeach()
    math(EXPR length "${end} - ${start}")
    string(SUBSTRING "${sketch_dispatch_source}" ${start} ${length} region)
    string(SUBSTRING "${sketch_dispatch_source}" 0 ${start} prefix)
    string(REGEX MATCHALL "\n" newlines "${prefix}")
    list(LENGTH newlines line)
    math(EXPR line "${line} + 1")
    file(WRITE "${sketch_dispatch_generated}/${output}"
        "// Generated verbatim from arduino.ino; do not edit.\n#line ${line} \"${sketch_dispatch_sketch}\"\n${region}\n")
endfunction()

# abortCalibrationForCommand, noteFollowerLine, handleActuatorCalibrationCommand.
extract_sketch_dispatch_region(calibration_hooks.inc
    "// H, J, B and T stop calibration before they run"
    "const size_t CMD_BUF_SIZE = 18;")
extract_sketch_dispatch_region(command_buffer.inc
    "const size_t CMD_BUF_SIZE = 18;"
    "unsigned long lastTelemetry = 0;")
# handleCalibrationCommand up to its PWR_SENSE tail. That tail (bench-only
# power calibration, untouched by fw3) ends in an `if` whose false branch no
# parsed command can take, so it would hold the 100 % branch gate down; the
# test closes the function with a stub instead.
extract_sketch_dispatch_region(handle_calibration_head.inc
    "static void handleCalibrationCommand(const String& line)"
    "    PowerCalibrationCommand command = {")
# readVerLine and parseVerToken (V on the leader).
extract_sketch_dispatch_region(version_query.inc
    "static String readVerLine(HardwareSerial* port, BoardRole role, unsigned long timeout_ms)"
    "void loop()")
# The command dispatch: T, B, J, C, H, V and everything else.
extract_sketch_dispatch_region(dispatch_loop.inc
    "    while (mainSerial->available())"
    "    // Drain follower serial so RX buffers don't overflow")

target_include_directories(test_sketch_dispatch PRIVATE
    "${sketch_dispatch_generated}"
    "${CMAKE_CURRENT_SOURCE_DIR}/fakes")
if(NOT MSVC)
    # The sketch's two-field ActuatorCalibrationRequest initializer (the
    # leg mask zero-initializes), as in firmware/sim/host.
    target_compile_options(test_sketch_dispatch PRIVATE -Wno-missing-field-initializers -Wno-sign-compare)
endif()
