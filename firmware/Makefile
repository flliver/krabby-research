# Krabby Arduino Mega 2560 firmware — compile and upload via arduino-cli.
#
# Usage (from krabby-research):
#   make -C firmware upload-firmware
#   make -C firmware upload-firmware PORT=COM5
#   make -C firmware upload-firmware PIN_REV=1
#   make -C firmware compile-firmware          # compile only, no upload
#   make -C firmware host-actuator             # host library (actuator_manager.h + sim Arduino.h)
#
# Remote flashing (boards on another host you reach over SSH, e.g. a Jetson Orin
# with the USB hub): compile here, copy the .hex over, run avrdude on the remote.
#   make -C firmware flash-remote REMOTE=user@orin PORT=/dev/ttyACM0
#   make -C firmware flash-remote REMOTE=orin PORT=/dev/ttyACM0 PIN_REV=1
# PORT is the serial device *on REMOTE*; the remote needs avrdude installed
# (apt install avrdude) and permission on the port (dialout group). Flash boards
# one at a time, passing each board's PORT.
#
# Prerequisites: arduino-cli on PATH, pyserial for auto-detect (pip install pyserial).
# Windows: winget install GnuWin32.Make, then add GnuWin32\bin to PATH.

ARDUINO_CLI ?= arduino-cli
CMAKE       ?= cmake
CTEST       ?= ctest
PYTEST      ?= pytest
FQBN        ?= arduino:avr:mega
PIN_REV     ?= 3
SKETCH      := $(CURDIR)/arduino

# Remote flashing (flash-remote): compile here, flash on REMOTE via avrdude.
# NOTE: no trailing inline comments on these — make would fold the padding spaces
# into the value and corrupt the .hex path / ssh target.
REMOTE      ?=
AVRDUDE     ?= avrdude
SSH         ?= ssh
SCP         ?= scp
BUILD_DIR   := $(CURDIR)/build
REPO_ROOT   := $(abspath $(CURDIR)/..)
NATIVE_TEST_SOURCE := $(REPO_ROOT)/tests/native/firmware
NATIVE_TEST_BUILD  := $(REPO_ROOT)/build/native-firmware-tests
NATIVE_COVERAGE_BUILD := $(REPO_ROOT)/build/native-firmware-coverage
GCOVR       ?= gcovr
GCOV        ?= gcov
HEX         := $(BUILD_DIR)/arduino.ino.hex
REMOTE_HEX  ?= /tmp/krabby-firmware.hex

ifeq ($(OS),Windows_NT)
PYTHON ?= python
else
PYTHON ?= python3
endif

# Repo venv (cantools for STM DBC codegen). Override: make stm-dbc VENV_PYTHON=/path/to/python
VENV_PYTHON ?= $(REPO_ROOT)/.venv/bin/python
STM_DBC_DIR   := $(CURDIR)/stm/dbc
STM_DBC_GEN   := $(STM_DBC_DIR)/generated
STM_SRC_DIR   := $(CURDIR)/stm
STM_FW_BUILD  := $(BUILD_DIR)/stm-leg
STM_HOST_BUILD := $(BUILD_DIR)/stm-host
KRABBY_HW_FIRMWARE := $(REPO_ROOT)/firmware/stm/cubemx
ARM_NONE_EABI_GCC := $(shell command -v arm-none-eabi-gcc 2>/dev/null)

# Always bake in the 256-byte serial RX buffer. The leader forwards ~200-byte
# follower telemetry lines from Serial1/Serial2; the AVR core's 64-byte default
# RX buffer drops the middle of those lines and the host logs "can't keep up".
# CI (.github/workflows/publish-firmware.yml) and firmware/install.py's
# platform.local.txt already pass this define; passing it here too makes
# `make compile/upload-firmware` produce an identical binary regardless of
# whether install.py ran, the host OS, or which AVR core version is installed.
# KRABBY_PIN_REV is passed explicitly as well (board_pins.h defaults to 3 when
# undefined, so -DKRABBY_PIN_REV=3 is a harmless no-op for the default build).
BUILD_PROPS := --build-property "compiler.cpp.extra_flags=-DSERIAL_RX_BUFFER_SIZE=256 -DKRABBY_PIN_REV=$(PIN_REV)" \
               --build-property "compiler.c.extra_flags=-DSERIAL_RX_BUFFER_SIZE=256 -DKRABBY_PIN_REV=$(PIN_REV)"

# Auto-detect serial port for upload-firmware (only when PORT not provided).
ifneq ($(filter upload-firmware,$(MAKECMDGOALS)),)
ifeq ($(strip $(PORT)),)
ifeq ($(OS),Windows_NT)
PORT := $(shell $(PYTHON) "$(CURDIR)/scripts/detect_mcu_port.py" 2>NUL)
else
PORT := $(shell $(PYTHON) "$(CURDIR)/scripts/detect_mcu_port.py" 2>/dev/null)
endif
endif
ifeq ($(strip $(PORT)),)
$(error No serial port found. Pass PORT=COMx or install pyserial for auto-detect)
endif
$(info Using PORT=$(PORT))
endif

.PHONY: arduino-core fetch-libs compile-firmware upload-firmware flash-remote host-actuator test-native test-native-coverage test-firmware test-firmware-isaac stm-dbc stm-build stm-firmware host-stm

# MCU leg firmware (KRABBY_STM_BUILD_FIRMWARE=ON). App link base must stay aligned with
# OpenBLT layout in firmware/stm/bootloader/ (see firmware/stm/docs/FLASH.md).
# Ninja is pinned: the generator sets the link order, so a Unix Makefiles build gives the
# same code at different addresses. The released and bench-flashed images are Ninja builds.
# A build dir configured earlier with another generator must be deleted first.
stm-build:
ifdef ARM_NONE_EABI_GCC
	$(CMAKE) -S "$(STM_SRC_DIR)" -B "$(STM_FW_BUILD)" -G Ninja -DKRABBY_STM_BUILD_FIRMWARE=ON \
		-DCMAKE_TOOLCHAIN_FILE="$(STM_SRC_DIR)/cmake/gcc-arm-none-eabi.cmake" \
		-DKRABBY_HW_FIRMWARE="$(KRABBY_HW_FIRMWARE)"
	$(CMAKE) --build "$(STM_FW_BUILD)" --target krabby_leg_app
else
	@echo "arm-none-eabi-gcc not on PATH; stm-build uses host compiler (smoke link only)" >&2
	$(CMAKE) -S "$(STM_SRC_DIR)" -B "$(STM_FW_BUILD)" -DKRABBY_STM_BUILD_FIRMWARE=ON
	$(CMAKE) --build "$(STM_FW_BUILD)" --target krabby_leg_app
endif

# Deprecated alias — use stm-build.
stm-firmware: stm-build

# Host shared library: core + Isaac/CAN sim → firmware/build/stm-host/libkrabby_stm_host.so
host-stm:
	$(CMAKE) -S "$(STM_SRC_DIR)" -B "$(STM_HOST_BUILD)" -DKRABBY_STM_HOST_LIBRARY=ON
	$(CMAKE) --build "$(STM_HOST_BUILD)" --target krabby_stm_host

# CAN-FD DBC → C for leg-board firmware (committed under stm/dbc/generated/).
stm-dbc:
	@test -x "$(VENV_PYTHON)" || { echo "ERROR: $(VENV_PYTHON) not found; create repo .venv and pip install cantools"; exit 1; }
	"$(VENV_PYTHON)" "$(STM_DBC_DIR)/regenerate_c.py" --python "$(VENV_PYTHON)"
	sha256sum "$(STM_DBC_DIR)/krabby.dbc" | awk '{print $$1}' > "$(STM_DBC_DIR)/krabby.sha256"
	@echo "Regenerated $(STM_DBC_GEN)/krabby.{c,h} and refreshed krabby.sha256"

host-actuator:
	$(CMAKE) -S "$(NATIVE_TEST_SOURCE)" -B "$(NATIVE_TEST_BUILD)"
	$(CMAKE) --build "$(NATIVE_TEST_BUILD)" --target krabby_firmware_actuator_host krabby_host

test-native:
	$(CMAKE) -S "$(NATIVE_TEST_SOURCE)" -B "$(NATIVE_TEST_BUILD)"
	$(CMAKE) --build "$(NATIVE_TEST_BUILD)"
	$(CMAKE) --build "$(NATIVE_TEST_BUILD)" --target krabby_host
	$(CTEST) --test-dir "$(NATIVE_TEST_BUILD)" --output-on-failure

# The filter must name real files -- a filter matching
# nothing reports 0% and fails, it does not pass vacuously.
test-native-coverage: test-native
	# Rebuild to exclude stale .gcda/.gcno data. Reuse fetched sources from the test build.
	$(CMAKE) -E rm -rf "$(NATIVE_COVERAGE_BUILD)"
	$(CMAKE) -S "$(NATIVE_TEST_SOURCE)" -B "$(NATIVE_COVERAGE_BUILD)" \
		-DKRABBY_NATIVE_COVERAGE=ON \
		-DFETCHCONTENT_SOURCE_DIR_UNITY="$(NATIVE_TEST_BUILD)/_deps/unity-src" \
		-DFETCHCONTENT_SOURCE_DIR_SPARKFUN_TOOLKIT="$(NATIVE_TEST_BUILD)/_deps/sparkfun_toolkit-src" \
		-DFETCHCONTENT_SOURCE_DIR_SPARKFUN_INA2XX="$(NATIVE_TEST_BUILD)/_deps/sparkfun_ina2xx-src"
	$(CMAKE) --build "$(NATIVE_COVERAGE_BUILD)"
	$(CTEST) --test-dir "$(NATIVE_COVERAGE_BUILD)" --output-on-failure
	$(CMAKE) -E chdir "$(REPO_ROOT)" $(GCOVR) --root . "$(NATIVE_COVERAGE_BUILD)" \
		--gcov-executable "$(GCOV)" \
		--gcov-exclude-directory '.*/CMakeFiles/oled_trace\.dir/.*' \
		--filter 'firmware/arduino/src/units/.*' \
		--filter 'firmware/arduino/actuator_manager\.h$$' \
		--filter 'firmware/arduino/src/(actuator|cli|display|imu|power_monitor|power_safety)/.*' \
		--filter 'firmware/arduino/src/periodic_timer\.h$$' \
		--exclude-unreachable-branches --exclude-throw-branches \
		--txt --print-summary --fail-under-line 90 --fail-under-branch 88

	# Only the verbatim extracted sketch regions, not whole-sketch coverage.
	$(CMAKE) -E chdir "$(REPO_ROOT)" $(GCOVR) --root . "$(NATIVE_COVERAGE_BUILD)" \
		--gcov-executable "$(GCOV)" \
		--filter 'firmware/arduino/arduino\.ino$$' \
		--exclude-unreachable-branches --exclude-throw-branches \
		--txt --print-summary --fail-under-line 100 --fail-under-branch 100

test-firmware: test-native
	cd "$(REPO_ROOT)" && $(PYTEST) -q tests/unit/firmware

# Isaac Sim smoke / integration (krabby-isaacsim image; see images/isaacsim/README.md).
# host-actuator first: the loop test loads libkrabby_host from the mounted build dir.
test-firmware-isaac: host-actuator host-stm
	"$(REPO_ROOT)/images/isaacsim/run_firmware_isaac_pytest.sh"

# Pinned to the core version the bench-verified hex was built with; bump
# deliberately, together with the CI cache key in publish-firmware.yml.
arduino-core:
	$(ARDUINO_CLI) core install arduino:avr@1.8.8

# The SparkFun LSM6DSO library is not in the Arduino Library Manager index, so
# it installs from git. Pinned to a commit, not a tag: a commit hash covers the
# whole tree, so a re-tag or force-push upstream fails the fetch instead of
# silently changing the build. --git-url requires enable_unsafe_install, set
# per-command via the environment so no global arduino-cli config changes.
# The install directory is named from the library's own library.properties, not
# the repo; note the neighbouring SparkFun_Qwiic_6Dof_-_LSM6DS0 (zero) is a
# different part. The stamp records the installed pin so a warm sketchbook skips
# the clone, while a bump to LSM6DSO_LIB_REF re-fetches.
LSM6DSO_LIB_URL := https://github.com/sparkfun/SparkFun_Qwiic_6DoF_LSM6DSO_Arduino_Library.git
LSM6DSO_LIB_REF := 4addc5ffd7cb71a0481aee259ab85c232aa92afe
LSM6DSO_LIB_DIR := SparkFun_Qwiic_6Dof_-_LSM6DSO

# Versions from 1.0.14 compile a CH1120 driver that includes C++ <map>, which the
# AVR toolchain lacks. 1.0.13 is the last that builds for AVR.
OLED_LIB := SparkFun Qwiic OLED Arduino Library@1.0.13
INA228_LIB := SparkFun INA2XX Arduino Library@1.0.0
SPARKFUN_TOOLKIT_LIB := SparkFun Toolkit@1.2.0

fetch-libs:
	@installed="$$($(ARDUINO_CLI) config get directories.user)/libraries/$(LSM6DSO_LIB_DIR)"; \
	if [ "$$(cat "$$installed/.krabby-pin" 2>/dev/null)" = "$(LSM6DSO_LIB_REF)" ]; then \
		echo "$(LSM6DSO_LIB_DIR) already at $(LSM6DSO_LIB_REF); skipping fetch"; \
	else \
		ARDUINO_LIBRARY_ENABLE_UNSAFE_INSTALL=true $(ARDUINO_CLI) lib install \
			--git-url "$(LSM6DSO_LIB_URL)#$(LSM6DSO_LIB_REF)" && \
		echo "$(LSM6DSO_LIB_REF)" > "$$installed/.krabby-pin"; \
	fi
	$(ARDUINO_CLI) lib install "$(OLED_LIB)"
	$(ARDUINO_CLI) lib install "$(SPARKFUN_TOOLKIT_LIB)"
	$(ARDUINO_CLI) lib install "$(INA228_LIB)"

compile-firmware: arduino-core fetch-libs
	$(ARDUINO_CLI) compile --fqbn $(FQBN) $(BUILD_PROPS) --output-dir "$(BUILD_DIR)" $(SKETCH)

upload-firmware: compile-firmware
	$(ARDUINO_CLI) upload -p "$(PORT)" --fqbn $(FQBN) --input-dir "$(BUILD_DIR)" $(SKETCH)

# Flash that same locally-built image onto a board attached to REMOTE over SSH (no
# S3): copy the .hex over and run avrdude there. avrdude -c wiring talks to the stock
# Arduino bootloader, same as cmd_update's _flash().
flash-remote: compile-firmware
	@test -n "$(REMOTE)" || { echo "ERROR: set REMOTE=user@host (the machine the boards are plugged into)"; exit 1; }
	@test -n "$(strip $(PORT))" || { echo "ERROR: set PORT=/dev/ttyACMx (the board's serial device on $(REMOTE))"; exit 1; }
	$(SCP) "$(HEX)" "$(REMOTE):$(REMOTE_HEX)"
	$(SSH) "$(REMOTE)" "$(AVRDUDE) -p m2560 -c wiring -P '$(PORT)' -b 115200 -D -U flash:w:$(REMOTE_HEX):i"
