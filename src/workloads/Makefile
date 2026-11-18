CC = gcc
CFLAGS = -O2 -Wall -march=native
# Override on the command line: make GEM5_PATH=/path/to/gem5 gem5
GEM5_PATH ?= /home/kaes/gem5
GEM5_INC = -I$(GEM5_PATH)/include
GEM5_LIB = -L$(GEM5_PATH)/util/m5/build/x86/out -lm5

TARGETS = sweep_workload moe_workload early_exit_workload magnifier_workload
TARGETS_GEM5 = sweep_workload_gem5 moe_workload_gem5 early_exit_workload_gem5 magnifier_workload_gem5

all: native gem5

native: $(TARGETS)

gem5: $(TARGETS_GEM5)

sweep_workload: sweep_workload.c ../common/amx_gem5.h
	$(CC) $(CFLAGS) $< -o $@

moe_workload: moe_workload.c ../common/amx_gem5.h
	$(CC) $(CFLAGS) $< -o $@

early_exit_workload: early_exit_workload.c ../common/amx_gem5.h
	$(CC) $(CFLAGS) $< -o $@

magnifier_workload: magnifier_workload.c ../common/amx_gem5.h
	$(CC) $(CFLAGS) $< -o $@

sweep_workload_gem5: sweep_workload.c ../common/amx_gem5.h
	$(CC) $(CFLAGS) -DUSE_GEM5_M5OPS $(GEM5_INC) $< $(GEM5_LIB) -o $@

moe_workload_gem5: moe_workload.c ../common/amx_gem5.h
	$(CC) $(CFLAGS) -DUSE_GEM5_M5OPS $(GEM5_INC) $< $(GEM5_LIB) -o $@

early_exit_workload_gem5: early_exit_workload.c ../common/amx_gem5.h
	$(CC) $(CFLAGS) -DUSE_GEM5_M5OPS $(GEM5_INC) $< $(GEM5_LIB) -o $@

magnifier_workload_gem5: magnifier_workload.c ../common/amx_gem5.h
	$(CC) $(CFLAGS) -DUSE_GEM5_M5OPS $(GEM5_INC) $< $(GEM5_LIB) -o $@

clean:
	rm -f $(TARGETS) $(TARGETS_GEM5) *.o
