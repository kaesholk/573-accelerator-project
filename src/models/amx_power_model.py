"""
AMX Power Gating & Latency Model for gem5 & Architectural Simulation
Calibrated against Intel Xeon Gold 5420+ (Sapphire Rapids) measurements from:
"GATEBLEED: Exploiting On-Core Accelerator Power Gating for High Performance & Stealthy Attacks on AI"
(arXiv:2507.17033)
"""

import math
import numpy as np
from enum import Enum
from typing import Dict, Tuple, List, Optional

class DefenseMode(Enum):
    BASELINE = "baseline"                   # Standard unmitigated staged power gating
    ALWAYS_WARM = "always_warm"             # Lock in Warm state (0 wakeup latency, ~12% power overhead)
    ALWAYS_COLD = "always_cold"             # Lock in PG4 state (max latency ~20k cyc, 0% power overhead)
    FIXED_PG1 = "fixed_pg1"                 # Lock in PG1 state (600 cyc latency, ~8.1% power overhead)
    FIXED_PG2 = "fixed_pg2"                 # Lock in PG2 state (6,000 cyc latency, ~5.0% power overhead)
    RESET_ON_CONTEXT_SWITCH = "reset_on_cs" # OS resets AMX state to PG4 on context switch
    COMPILER_PADDING = "compiler_padding"   # Balanced dummy AMX ops on non-AMX branches
    MICROCODE_FIXED = "microcode_fixed"     # Microcode pads all TMUL ops to uniform latency

class AMXPowerState(Enum):
    WARM = 0
    PG1 = 1
    PG2 = 2
    PG3 = 3
    PG4 = 4

class AMXPowerGatingModel:
    """
    Simulates the 5 distinct power-gating states of Intel AMX,
    calculating cycle-accurate latencies, power dissipation, and defense interventions.
    """
    # Thresholds in CPU cycles for transitioning into colder states
    THRESHOLDS = {
        AMXPowerState.PG1: 1_000,
        AMXPowerState.PG2: 10_000,
        AMXPowerState.PG3: 1_000_000,
        AMXPowerState.PG4: 100_000_000,
    }

    # TDPBSSD latencies (CPU cycles) in each state
    LATENCIES = {
        AMXPowerState.WARM: 50,
        AMXPowerState.PG1: 600,
        AMXPowerState.PG2: 6000,  # ~3000 if C1E enabled, 6000 baseline
        AMXPowerState.PG3: 9000,
        AMXPowerState.PG4: 20000,
    }

    # Baseline CPU Package Power draw (Watts) per state (from Figure 5)
    POWER_WATTS = {
        AMXPowerState.WARM: 142.08,
        AMXPowerState.PG1: 141.48,
        AMXPowerState.PG2: 140.23,
        AMXPowerState.PG3: 139.12,
        AMXPowerState.PG4: 138.49,
    }

    # Dynamic energy per AMX instruction (Joules)
    ENERGY_PER_OP_J = 1.5e-8

    def __init__(self, defense: DefenseMode = DefenseMode.BASELINE, cpu_freq_ghz: float = 2.0):
        self.defense = defense
        self.cpu_freq_ghz = cpu_freq_ghz
        self.cycle_time_ns = 1.0 / cpu_freq_ghz
        self.reset()

    def reset(self):
        """Reset accelerator to initial state (Cold State 4 on boot)."""
        self.current_cycle = 0
        self.last_amx_cycle = 0
        self.current_state = AMXPowerState.PG4
        self.total_invocations = 0
        self.state_counts = {s: 0 for s in AMXPowerState}
        self.total_latency_cycles = 0
        self.total_energy_joules = 0.0
        self.history = []  # List of (cycle, latency, state, defense)

    def _determine_state_at_cycle(self, cycle: int) -> AMXPowerState:
        """Determine what power state AMX would be in at given cycle based on idle time."""
        if self.defense == DefenseMode.ALWAYS_WARM:
            return AMXPowerState.WARM
        elif self.defense == DefenseMode.ALWAYS_COLD:
            return AMXPowerState.PG4
        elif self.defense == DefenseMode.FIXED_PG1:
            return AMXPowerState.PG1
        elif self.defense == DefenseMode.FIXED_PG2:
            return AMXPowerState.PG2

        if self.last_amx_cycle == 0:
            return AMXPowerState.PG4

        idle = max(0, cycle - self.last_amx_cycle)
        if idle >= self.THRESHOLDS[AMXPowerState.PG4]:
            return AMXPowerState.PG4
        elif idle >= self.THRESHOLDS[AMXPowerState.PG3]:
            return AMXPowerState.PG3
        elif idle >= self.THRESHOLDS[AMXPowerState.PG2]:
            return AMXPowerState.PG2
        elif idle >= self.THRESHOLDS[AMXPowerState.PG1]:
            return AMXPowerState.PG1
        else:
            return AMXPowerState.WARM

    def trigger_matmul(self, current_cycle: int, is_padded_dummy: bool = False) -> Tuple[int, AMXPowerState]:
        """
        Executes an AMX matmul at `current_cycle`.
        Returns (execution_latency_in_cycles, state_at_dispatch).
        """
        self.current_cycle = max(self.current_cycle, current_cycle)
        state_at_dispatch = self._determine_state_at_cycle(self.current_cycle)

        # Compute latency based on state and active defense
        if self.defense == DefenseMode.MICROCODE_FIXED:
            # Microcode pads execution to constant latency (e.g., 1000 cycles)
            latency = 1000
        else:
            latency = self.LATENCIES[state_at_dispatch]

        # Account for static energy over the elapsed idle interval
        if self.last_amx_cycle > 0:
            idle_cycles = max(0, self.current_cycle - self.last_amx_cycle)
            idle_time_sec = idle_cycles * (self.cycle_time_ns * 1e-9)
            avg_power = self.POWER_WATTS[state_at_dispatch]
            self.total_energy_joules += avg_power * idle_time_sec

        # Dynamic energy for the instruction
        self.total_energy_joules += self.ENERGY_PER_OP_J

        # Update stats
        self.total_invocations += 1
        self.state_counts[state_at_dispatch] += 1
        self.total_latency_cycles += latency

        # After execution, accelerator is left in Warm state
        if self.defense == DefenseMode.ALWAYS_COLD:
            self.current_state = AMXPowerState.PG4
        elif self.defense == DefenseMode.FIXED_PG1:
            self.current_state = AMXPowerState.PG1
        elif self.defense == DefenseMode.FIXED_PG2:
            self.current_state = AMXPowerState.PG2
        else:
            self.current_state = AMXPowerState.WARM

        self.last_amx_cycle = self.current_cycle + latency
        self.current_cycle = self.last_amx_cycle

        self.history.append((self.current_cycle, latency, state_at_dispatch, self.defense))
        return latency, state_at_dispatch

    def context_switch(self, switch_cycle: int):
        """Simulate an OS context switch event."""
        self.current_cycle = max(self.current_cycle, switch_cycle)
        if self.defense == DefenseMode.RESET_ON_CONTEXT_SWITCH:
            # OS executes reset (TILERELEASE), forcing AMX into coldest state
            self.last_amx_cycle = 0
            self.current_state = AMXPowerState.PG4

    def advance_time(self, cycles: int):
        """Advance simulation clock by given cycles."""
        self.current_cycle += cycles

    def get_summary_stats(self) -> Dict:
        """Returns performance and power statistics."""
        return {
            "total_invocations": self.total_invocations,
            "state_counts": {s.name: c for s, c in self.state_counts.items()},
            "avg_latency_cycles": (self.total_latency_cycles / self.total_invocations) if self.total_invocations > 0 else 0,
            "total_latency_cycles": self.total_latency_cycles,
            "total_energy_joules": self.total_energy_joules,
            "active_defense": self.defense.value
        }
