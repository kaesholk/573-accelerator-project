"""
gem5 System Hierarchy Components for AMX Power Gating Simulation
Configures CPU, Caches, Memory, and System Buses.
"""

import m5
from m5.objects import *

class L1ICache(Cache):
    """L1 Instruction Cache (32KB, 8-way, 1ns latency)"""
    size = '32KiB'
    assoc = 8
    tag_latency = 1
    data_latency = 1
    response_latency = 1
    mshrs = 8
    tgts_per_mshr = 8

class L1DCache(Cache):
    """L1 Data Cache (32KB, 8-way, 1ns latency) matching Xeon Scalable"""
    size = '32KiB'
    assoc = 8
    tag_latency = 1
    data_latency = 1
    response_latency = 1
    mshrs = 16
    tgts_per_mshr = 8
    write_buffers = 16

class L2Cache(Cache):
    """L2 Unified Cache (2MB, 16-way, 10ns latency)"""
    size = '2MiB'
    assoc = 16
    tag_latency = 10
    data_latency = 10
    response_latency = 10
    mshrs = 32
    tgts_per_mshr = 16
    write_buffers = 32

def create_x86_system(cpu_type='TimingSimpleCPU', cpu_clock='2.0GHz', memory_size='2GiB'):
    """Creates a complete gem5 System object configured for X86 execution."""
    system = System()
    system.clk_domain = SrcClockDomain()
    system.clk_domain.clock = cpu_clock
    system.clk_domain.voltage_domain = VoltageDomain()

    system.mem_mode = 'timing'
    system.mem_ranges = [AddrRange(memory_size)]

    # Instantiate CPU
    if cpu_type == 'O3CPU':
        system.cpu = X86O3CPU()
    else:
        system.cpu = X86TimingSimpleCPU()

    # Create Caches
    system.cpu.icache = L1ICache()
    system.cpu.dcache = L1DCache()
    system.l2bus = L2XBar()
    system.l2cache = L2Cache()

    # Connect L1 to CPU
    system.cpu.icache.cpu_side = system.cpu.icache_port
    system.cpu.dcache.cpu_side = system.cpu.dcache_port

    # Connect L1 to L2 Bus
    system.cpu.icache.mem_side = system.l2bus.cpu_side_ports
    system.cpu.dcache.mem_side = system.l2bus.cpu_side_ports

    # Connect L2 Cache
    system.l2cache.cpu_side = system.l2bus.mem_side_port
    system.membus = SystemXBar()
    system.l2cache.mem_side = system.membus.cpu_side_ports

    # Interrupt Controller
    system.cpu.createInterruptController()
    system.cpu.interrupts[0].pio = system.membus.mem_side_ports
    system.cpu.interrupts[0].int_requestor = system.membus.cpu_side_ports
    system.cpu.interrupts[0].int_responder = system.membus.mem_side_ports

    # Memory Controller (DDR4 2400)
    system.mem_ctrl = MemCtrl()
    system.mem_ctrl.dram = DDR4_2400_16x4()
    system.mem_ctrl.dram.range = system.mem_ranges[0]
    system.mem_ctrl.port = system.membus.mem_side_ports

    system.system_port = system.membus.cpu_side_ports

    return system
