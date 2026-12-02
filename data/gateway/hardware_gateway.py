"""Hardware desta máquina: GPUs, RAM e CPU."""
import ctypes
import logging
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from uuid import UUID

from data.model.ollama_model import Gpu

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024
_NVIDIA_QUERY = ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"]
_GPU_VENDORS = {0x10DE, 0x1002, 0x8086}  # NVIDIA, AMD, Intel


def list_gpus() -> list[Gpu]:
    if sys.platform == "win32":
        gpus = _list_dxgi_gpus()
        return gpus or list_nvidia_gpus()
    if sys.platform == "linux":
        nvidia = list_nvidia_gpus()
        return nvidia + _list_vulkan_gpus(include_nvidia=not nvidia)
    return []


def list_nvidia_gpus() -> list[Gpu]:
    """Lê a VRAM das GPUs NVIDIA via nvidia-smi."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(
            _NVIDIA_QUERY, capture_output=True, text=True, timeout=5, check=True, creationflags=flags
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        name, total, free = parts
        try:
            gpus.append(Gpu(name=name, vram_total=int(total) * _MIB, vram_free=int(free) * _MIB))
        except ValueError:
            logger.warning("Linha do nvidia-smi ignorada: %r", line)
    return gpus


class _AdapterDesc(ctypes.Structure):
    # DXGI_ADAPTER_DESC1 usa SIZE_T para representar placas com mais de 4 GB.
    _fields_ = [
        ("description", ctypes.c_wchar * 128),
        ("vendor_id", ctypes.c_uint),
        ("device_id", ctypes.c_uint),
        ("subsystem_id", ctypes.c_uint),
        ("revision", ctypes.c_uint),
        ("dedicated_video_memory", ctypes.c_size_t),
        ("dedicated_system_memory", ctypes.c_size_t),
        ("shared_system_memory", ctypes.c_size_t),
        ("luid_low", ctypes.c_uint32),
        ("luid_high", ctypes.c_uint32),
        ("flags", ctypes.c_uint),
    ]


def _com_method(interface, index, result_type, *argument_types):
    vtable = ctypes.cast(interface, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    return ctypes.WINFUNCTYPE(result_type, ctypes.c_void_p, *argument_types)(vtable[index])


def _dxgi_adapters() -> list[_AdapterDesc]:
    factory = ctypes.c_void_p()
    iid_factory1 = (ctypes.c_ubyte * 16).from_buffer_copy(UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    create_factory = ctypes.windll.dxgi.CreateDXGIFactory1
    if create_factory(ctypes.byref(iid_factory1), ctypes.byref(factory)) != 0:
        return []

    # Slots das interfaces COM IUnknown, IDXGIFactory1 e IDXGIAdapter1.
    release_slot, enum_adapters1_slot, get_desc1_slot = 2, 12, 10
    enumerate_adapter = _com_method(
        factory, enum_adapters1_slot, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
    )
    adapters = []
    try:
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            if enumerate_adapter(factory, index, ctypes.byref(adapter)) != 0:
                break
            try:
                desc = _AdapterDesc()
                get_desc = _com_method(adapter, get_desc1_slot, ctypes.c_long, ctypes.POINTER(_AdapterDesc))
                if get_desc(adapter, ctypes.byref(desc)) == 0:
                    adapters.append(desc)
            finally:
                _com_method(adapter, release_slot, ctypes.c_ulong)(adapter)
            index += 1
    finally:
        _com_method(factory, release_slot, ctypes.c_ulong)(factory)
    return adapters


def _windows_dedicated_usage() -> dict[str, int]:
    # Contador do sistema por adaptador, incluindo a memória de outros processos.
    try:
        import pywintypes
        import win32pdh
    except ImportError:
        return {}
    try:
        query = win32pdh.OpenQuery()
        try:
            counter = win32pdh.AddEnglishCounter(query, r"\GPU Adapter Memory(*)\Dedicated Usage")
            win32pdh.CollectQueryData(query)
            values = win32pdh.GetFormattedCounterArray(counter, win32pdh.PDH_FMT_LARGE)
        finally:
            win32pdh.CloseQuery(query)
    except pywintypes.error:
        return {}
    return {name.lower(): value for name, value in values.items()}


def _adapter_counter_name(adapter: _AdapterDesc) -> str:
    return f"luid_0x{adapter.luid_high:08x}_0x{adapter.luid_low:08x}_phys_0"


def _adapter_model(adapter: _AdapterDesc) -> tuple[int, int, int, int]:
    return adapter.vendor_id, adapter.device_id, adapter.subsystem_id, adapter.revision


def _list_dxgi_gpus() -> list[Gpu]:
    try:
        adapters = _dxgi_adapters()
    except OSError:
        return []
    usage = _windows_dedicated_usage()
    measured_models = {_adapter_model(adapter) for adapter in adapters if _adapter_counter_name(adapter) in usage}
    gpus = []
    for adapter in adapters:
        if adapter.vendor_id not in _GPU_VENDORS or adapter.flags & 2:  # DXGI_ADAPTER_FLAG_SOFTWARE
            continue
        total = adapter.dedicated_video_memory
        counter = _adapter_counter_name(adapter)
        # O DXGI pode expor uma segunda entrada para a mesma placa sem contador próprio.
        if counter not in usage and _adapter_model(adapter) in measured_models:
            continue
        used = usage.get(counter, total)
        gpus.append(Gpu(name=adapter.description, vram_total=total, vram_free=max(0, total - used)))
    return gpus


def _list_vulkan_gpus(*, include_nvidia: bool) -> list[Gpu]:
    try:
        result = subprocess.run(["vulkaninfo", "--text"], capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return []

    gpus = []
    for device in re.split(r"^GPU\d+:\s*$", result.stdout, flags=re.MULTILINE)[1:]:
        vendor = re.search(r"^\s*vendorID\s*=\s*(0x[\da-fA-F]+)", device, re.MULTILINE)
        name = re.search(r"^\s*deviceName\s*=\s*(.+)$", device, re.MULTILINE)
        device_type = re.search(
            r"^\s*deviceType\s*=\s*PHYSICAL_DEVICE_TYPE_(DISCRETE|INTEGRATED)_GPU", device, re.MULTILINE
        )
        if not (vendor and name and device_type):
            continue
        vendor_id = int(vendor[1], 16)
        if vendor_id not in _GPU_VENDORS or (vendor_id == 0x10DE and not include_nvidia):
            continue

        total = free = 0
        # Uma iGPU usa RAM partilhada, que já entra na estimativa de RAM do catálogo.
        if device_type[1] == "DISCRETE":
            heap_section = device.partition("VkPhysicalDeviceMemoryProperties:")[2].partition("memoryTypes:")[0]
            for heap in re.split(r"memoryHeaps\[\d+\]:", heap_section)[1:]:
                if "MEMORY_HEAP_DEVICE_LOCAL_BIT" not in heap:
                    continue
                values = {key: int(value) for key, value in re.findall(r"(size|budget|usage)\s*=\s*(\d+)", heap)}
                size = values.get("size", 0)
                total += size
                free += min(size, max(0, values.get("budget", 0) - values.get("usage", 0)))
        gpus.append(Gpu(name=name[1].strip(), vram_total=total, vram_free=free))
    return gpus


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def read_memory() -> tuple[int, int]:
    """(RAM total, RAM disponível) em bytes."""
    if sys.platform == "win32":
        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.ullTotalPhys, status.ullAvailPhys
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values = {}
        for line in meminfo.read_text().splitlines():
            key, _, rest = line.partition(":")
            values[key] = int(rest.split()[0]) * 1024
        return values["MemTotal"], values.get("MemAvailable", values["MemFree"])
    page = os.sysconf("SC_PAGE_SIZE")
    total = os.sysconf("SC_PHYS_PAGES") * page
    try:
        available = os.sysconf("SC_AVPHYS_PAGES") * page
    except (ValueError, OSError):
        available = total
    return total, available


def read_cpu() -> tuple[str, int]:
    """(nome do processador, número de threads)."""
    name = ""
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        except OSError:
            name = ""
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                name = line.partition(":")[2]
                break
    return (name.strip() or platform.processor() or "CPU"), os.cpu_count() or 1
