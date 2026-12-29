"""Hardware and runtime environment detection for benchmark reports."""

import importlib.metadata
import os
import platform
import shutil
import subprocess


def _run_cmd(cmd, timeout=4):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return None


def _cpu_model():
    sys_name = platform.system()
    if sys_name == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    elif sys_name == "Darwin":
        brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand
    elif sys_name == "Windows":
        try:
            import winreg
            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path, 0, winreg.KEY_READ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                name = str(name).strip()
                if name:
                    return name
        except Exception:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _gpu_name(backend):
    if backend == "cuda" and shutil.which("nvidia-smi"):
        name = _run_cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        if name:
            return name.splitlines()[0].strip()
    elif backend == "metal":
        info = _run_cmd(["system_profiler", "SPDisplaysDataType"])
        if info:
            for line in info.splitlines():
                if "Chipset Model:" in line:
                    return line.split(":", 1)[1].strip()
        return "Apple Silicon GPU (Metal)"
    elif backend == "rocm":
        if shutil.which("rocminfo"):
            info = _run_cmd(["rocminfo"])
            if info:
                for line in info.splitlines():
                    if "Marketing Name:" in line and "AMD" in line:
                        return line.split(":", 1)[1].strip()
        if platform.system() == "Windows":
            ps = shutil.which("powershell") or shutil.which("pwsh")
            if ps:
                name = _run_cmd([
                    ps, "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_VideoController | "
                    "Where-Object { $_.Name -match 'AMD|Radeon' } | "
                    "Select-Object -First 1 -ExpandProperty Name)"
                ])
                if name:
                    return name.splitlines()[0].strip()
        return "AMD GPU (ROCm)"
    return "None"


def _juzhen_pkg_version():
    for pkg in ("pyjuzhen-cu12", "pyjuzhen-rocm7", "pyjuzhen"):
        try:
            return f"{pkg} {importlib.metadata.version(pkg)}"
        except importlib.metadata.PackageNotFoundError:
            continue
    return "juzhen (source)"


def collect_system_info(jz, device):
    backend = jz.backend()
    return {
        "device": device,
        "juzhen_package": _juzhen_pkg_version(),
        "juzhen_backend": backend,
        "has_gpu": bool(jz.has_gpu()),
        "gpu_name": _gpu_name(backend) if jz.has_gpu() else "None",
        "cpu_model": _cpu_model(),
        "cpu_cores": os.cpu_count() or 1,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS", "auto"),
    }
