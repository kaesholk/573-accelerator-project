"""
gem5 SE-Mode Simulation Driver for AMX Power Gating Workloads
Runs workload binaries, executes cycle-accurate simulation, and extracts timing stats.
"""

import sys
import os
import argparse
import m5
from m5.objects import *

# Add gem5_configs directory to python path
config_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(config_dir)
from system_components import create_x86_system

def run_simulation(binary_path, binary_args=None, cpu_type='TimingSimpleCPU', cpu_clock='2.0GHz'):
    system = create_x86_system(cpu_type=cpu_type, cpu_clock=cpu_clock)

    # Configure Process / Workload
    process = Process()
    cmd = [binary_path]
    if binary_args:
        cmd.extend(binary_args)
    process.cmd = cmd

    system.cpu.workload = process
    system.cpu.createThreads()

    # Instantiate root
    root = Root(full_system=False, system=system)
    m5.instantiate()

    print(f"[gem5] Starting simulation of {binary_path} with args {binary_args} on {cpu_type}...")
    exit_event = m5.simulate()

    print(f"[gem5] Simulation finished at tick {m5.curTick()} due to: {exit_event.getCause()}")
    print(f"[gem5] Simulated CPU Cycles: {m5.curTick() / 500} (at 2GHz, 500ps/cycle)")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run GateBleed workload in gem5")
    parser.add_argument("--binary", type=str, required=True, help="Path to workload executable")
    parser.add_argument("--args", nargs='*', default=[], help="Arguments for executable")
    parser.add_argument("--cpu", type=str, default="TimingSimpleCPU", choices=["TimingSimpleCPU", "O3CPU"])
    parser.add_argument("--clock", type=str, default="2.0GHz")

    parsed_args = parser.parse_args()
    run_simulation(parsed_args.binary, parsed_args.args, parsed_args.cpu, parsed_args.clock)
