"""Hardware desta máquina: GPUs NVIDIA, RAM e CPU. Só leitura, sem dependências extra."""
import ctypes
import logging
import os
import platform
import subprocess
import sys
from pathlib import Path

from data.model.ollama_model import Gpu

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024
_NVIDIA_QUERY = ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"]


def list_nvidia_gpus() -> list[Gpu]:
    """GPUs NVIDIA via nvidia-smi. O WMI do Windows corta a VRAM em 4 GB, por isso não serve.

    Sem nvidia-smi (sem placa NVIDIA, ou AMD/Intel) devolve lista vazia.
    """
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
