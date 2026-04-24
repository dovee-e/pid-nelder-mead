# ─────────────────────────────────────────────────────────────────────────────
# PID Auto-Tuning — Makefile
#
# Targets
# ───────
#   make              Build native executable (default)
#   make arm          Cross-compile embedded PID for ARM Cortex-M3/M4
#   make identify     Run Python system identification on the CSV dataset
#   make optimize     Run native optimiser (depends on plant_params.txt)
#   make visualize    Run Python visualisation
#   make pipeline     Full chain: generate → identify → optimize → visualize
#   make clean        Remove build artefacts
#
# Cross-compiler
# ──────────────
#   ARM target requires arm-none-eabi-gcc (part of GNU Arm Embedded Toolchain).
#   Download: https://developer.arm.com/tools-and-software/open-source-software/
#             developer-tools/gnu-toolchain/gnu-rm
#   On Debian/Ubuntu:  sudo apt install gcc-arm-none-eabi
#   On Windows (MSYS2): pacman -S mingw-w64-arm-none-eabi-gcc
# ─────────────────────────────────────────────────────────────────────────────

CC_NATIVE  := gcc
CC_ARM     := arm-none-eabi-gcc
PYTHON     := python

SRC        := pid_main.c pid_optimizer.c
HEADERS    := pid_optimizer.h
TARGET     := pid_autotuning

CFLAGS_NATIVE := -O2 -Wall -Wextra -std=c99 -lm
CFLAGS_ARM    := -mcpu=cortex-m3 -mthumb -O2 -Wall -std=c99 \
                  -ffunction-sections -fdata-sections \
                  -fno-exceptions \
                  -DEMBEDDED_BUILD

EMB_SRC    := embedded/pid_controller.c
EMB_HDR    := embedded/pid_controller.h
EMB_OBJ    := embedded/pid_controller.o

# ── Default: native build ─────────────────────────────────────────────────
.PHONY: all native arm identify optimize visualize pipeline clean

all: native

native: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	$(CC_NATIVE) $(SRC) -o $@ $(CFLAGS_NATIVE)
	@echo "Built: $(TARGET)"

# ── Embedded: cross-compile PID controller for ARM Cortex-M3 ─────────────
#   Compiles only the lean embedded/pid_controller.c (no optimiser, no malloc,
#   no printf).  Link this object into your STM32/nRF5x/RP2040 project.
arm: $(EMB_OBJ)

$(EMB_OBJ): $(EMB_SRC) $(EMB_HDR)
	@echo "Cross-compiling for ARM Cortex-M3…"
	$(CC_ARM) $(CFLAGS_ARM) -c $(EMB_SRC) -o $(EMB_OBJ)
	@echo ""
	@echo "  ✓  Object file: $(EMB_OBJ)"
	@echo "     Size:"
	@arm-none-eabi-size $(EMB_OBJ) 2>/dev/null || true
	@echo ""
	@echo "  Integrate into your firmware:"
	@echo "    arm-none-eabi-gcc your_main.c $(EMB_OBJ) \\"
	@echo "        -T STM32F103.ld -o firmware.elf"
	@echo "    arm-none-eabi-objcopy -O binary firmware.elf firmware.bin"

# ── Python steps ──────────────────────────────────────────────────────────
data/step_response_data.csv:
	$(PYTHON) download_dataset.py

plant_params.txt: data/step_response_data.csv
	$(PYTHON) system_identification.py --no-plot

identify: data/step_response_data.csv
	$(PYTHON) system_identification.py

optimize: $(TARGET) plant_params.txt
	./$(TARGET)

visualize:
	$(PYTHON) pid_visualize.py

# ── Full automated pipeline ───────────────────────────────────────────────
pipeline: data/step_response_data.csv $(TARGET)
	$(PYTHON) system_identification.py --no-plot
	./$(TARGET)
	$(PYTHON) pid_visualize.py

# ── Clean ─────────────────────────────────────────────────────────────────
clean:
	rm -f $(TARGET) $(EMB_OBJ)
	rm -f optimization_results.txt cost_history.txt \
	      zn_response.txt plant_params.txt \
	      PID_AutoTuning_Results.png pid_identification_results.png
	@echo "Clean done."
