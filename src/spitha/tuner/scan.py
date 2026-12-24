"""Cross-platform local hardware scanner and universal model recommendation engine."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from spitha.tuner.hardware import (
    HardwareProfile,
    LaunchPlan,
    ModelProfile,
    list_profiles,
    plan_launch,
)

GpuVendor = Literal["nvidia", "amd", "apple", "intel", "cpu", "unknown"]
FitTier = Literal["blazing", "fast_moe", "cpu_only", "tight", "too_large"]

_TIER_LABELS: dict[FitTier, str] = {
    "blazing": "⚡ 100% VRAM",
    "fast_moe": "🚀 Fast MoE Hybrid",
    "cpu_only": "💻 CPU RAM",
    "tight": "⚠ Tight",
    "too_large": "✗ Too Large",
}

_TIER_SORT_ORDER: dict[FitTier, int] = {
    "blazing": 0,
    "fast_moe": 1,
    "cpu_only": 2,
    "tight": 3,
    "too_large": 4,
}


@dataclass(slots=True)
class DetectedHardware:
    """Detected hardware capabilities of the local machine."""

    os_name: str
    cpu_name: str
    cpu_cores: int
    recommended_threads: int
    ram_total_gb: float
    ram_available_gb: float
    gpu_name: str
    vram_gb: float
    gpu_vendor: GpuVendor
    is_unified_memory: bool = False
    detection_notes: list[str] = field(default_factory=list)

    def to_hardware_profile(self) -> HardwareProfile:
        """Convert detected hardware into a HardwareProfile for `plan_launch`."""
        slug_source = self.gpu_name if self.vram_gb > 0 else "cpu-only"
        slug = re.sub(r"[^a-z0-9]+", "-", slug_source.lower()).strip("-") or "local-pc"
        return HardwareProfile(
            name=f"{slug}-{int(round(self.ram_total_gb))}gb",
            vram_gb=max(0.0, round(float(self.vram_gb), 1)),
            ram_gb=max(1.0, round(float(self.ram_total_gb), 1)),
            cpu_threads=max(1, int(self.recommended_threads)),
            gpu_name=self.gpu_name,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "os_name": self.os_name,
            "cpu_name": self.cpu_name,
            "cpu_cores": self.cpu_cores,
            "recommended_threads": self.recommended_threads,
            "ram_total_gb": self.ram_total_gb,
            "ram_available_gb": self.ram_available_gb,
            "gpu_name": self.gpu_name,
            "vram_gb": self.vram_gb,
            "gpu_vendor": self.gpu_vendor,
            "is_unified_memory": self.is_unified_memory,
            "detection_notes": list(self.detection_notes),
        }


@dataclass(slots=True)
class ModelRecommendation:
    """Tailored fit assessment and launch plan for a curated model on a given machine."""

    profile: ModelProfile
    tier: FitTier
    fit_label: str
    est_vram_gb: float
    est_ram_gb: float
    cpu_moe_layers: int
    launch_plan: LaunchPlan
    summary: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "key": self.profile.key,
            "display_name": self.profile.display_name,
            "default_quant": self.profile.default_quant,
            "file_size_gb": self.profile.file_size_gb,
            "is_moe": self.profile.is_moe,
            "tier": self.tier,
            "fit_label": self.fit_label,
            "est_vram_gb": self.est_vram_gb,
            "est_ram_gb": self.est_ram_gb,
            "cpu_moe_layers": self.cpu_moe_layers,
            "n_gpu_layers": self.launch_plan.n_gpu_layers,
            "use_override_tensor": self.launch_plan.use_override_tensor,
            "summary": self.summary,
            "launch_command": f"spitha launch {self.profile.key}",
        }


def _run_cmd(args: list[str], *, timeout_s: float = 4.0) -> str | None:
    """Run an external inspection command safely without raising on missing binaries."""
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    output = completed.stdout.strip()
    return output or None


def compute_recommended_threads(cores: int) -> int:
    """Compute a safe llama-server CPU thread count from logical CPU core count."""
    if cores <= 2:
        return 1
    if cores <= 4:
        return max(1, cores - 2)
    return max(2, min(cores // 2, 12))


def _parse_proc_cpuinfo(text: str) -> str:
    """Extract human-readable CPU model name from Linux `/proc/cpuinfo`."""
    fallback = ""
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        k = key.strip().lower()
        v = val.strip()
        if not v:
            continue
        if k == "model name":
            return v
        # ARM / Raspberry Pi uses `Model` or `Hardware`; ignore numeric x86 `model : 142`.
        if k in ("hardware", "model") and not v.isdigit() and not fallback:
            fallback = v
    return fallback


def _detect_cpu(system: str) -> tuple[str, int, int]:
    """Detect (cpu_name, logical_cores, recommended_threads) across Linux/macOS/Windows."""
    cores = max(1, os.cpu_count() or 4)
    threads = compute_recommended_threads(cores)
    cpu_name = ""

    if system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            try:
                cpu_name = _parse_proc_cpuinfo(cpuinfo.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    elif system == "Darwin":
        cpu_name = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) or ""
    elif system == "Windows":
        cpu_name = (
            _run_cmd(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ]
            )
            or ""
        )

    if not cpu_name:
        cpu_name = platform.processor().strip() or platform.machine().strip() or "Unknown CPU"

    return cpu_name, cores, threads


def _parse_proc_meminfo(text: str) -> tuple[float, float] | None:
    """Parse Linux `/proc/meminfo` text into (total_gb, available_gb)."""
    total_kb = 0
    avail_kb = 0
    free_kb = 0
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                total_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                avail_kb = int(parts[1])
        elif line.startswith("MemFree:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                free_kb = int(parts[1])
    if total_kb <= 0:
        return None
    if avail_kb <= 0:
        avail_kb = free_kb
    gib = 1024.0 * 1024.0
    return round(total_kb / gib, 1), round(avail_kb / gib, 1)


def _detect_ram_windows() -> tuple[float, float] | None:
    """Query Windows system RAM using ctypes GlobalMemoryStatusEx."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None

    class _MemoryStatusEx(ctypes.Structure):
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

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    try:
        ok = windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    except (AttributeError, OSError):
        return None
    if not ok or status.ullTotalPhys <= 0:
        return None
    gib = float(1024**3)
    return round(status.ullTotalPhys / gib, 1), round(status.ullAvailPhys / gib, 1)


def _detect_ram_macos() -> tuple[float, float] | None:
    """Query macOS RAM via `sysctl -n hw.memsize` and `vm_stat`."""
    raw_total = _run_cmd(["sysctl", "-n", "hw.memsize"])
    if not raw_total or not raw_total.isdigit():
        return None
    total_bytes = int(raw_total)
    total_gb = round(total_bytes / (1024.0**3), 1)

    avail_gb: float | None = None
    vm_out = _run_cmd(["vm_stat"])
    if vm_out:
        page_size = 4096
        m_page = re.search(r"page size of (\d+) bytes", vm_out)
        if m_page:
            page_size = int(m_page.group(1))
        free_pages = 0
        for label in ("Pages free", "Pages inactive", "Pages speculative"):
            m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", vm_out)
            if m:
                free_pages += int(m.group(1))
        if free_pages > 0:
            avail_gb = round((free_pages * page_size) / (1024.0**3), 1)

    if avail_gb is None:
        avail_gb = round(total_gb * 0.65, 1)
    return total_gb, min(total_gb, avail_gb)


def _detect_ram(system: str) -> tuple[float, float, list[str]]:
    """Detect (ram_total_gb, ram_available_gb, notes) across Linux/Windows/macOS."""
    notes: list[str] = []
    if system == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                parsed = _parse_proc_meminfo(meminfo.read_text(encoding="utf-8", errors="replace"))
                if parsed is not None:
                    return parsed[0], parsed[1], notes
            except OSError:
                pass
    elif system == "Windows":
        parsed = _detect_ram_windows()
        if parsed is not None:
            return parsed[0], parsed[1], notes
    elif system == "Darwin":
        parsed = _detect_ram_macos()
        if parsed is not None:
            return parsed[0], parsed[1], notes

    notes.append("Could not read exact OS RAM metrics; defaulting to 16.0 GB estimate.")
    return 16.0, 12.0, notes


def _parse_nvidia_smi_output(output: str) -> tuple[str, float, list[str]] | None:
    """Parse `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` output."""
    gpus: list[tuple[str, float]] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or "," not in line:
            continue
        name_part, mem_part = line.rsplit(",", 1)
        name = name_part.strip()
        mem_str = mem_part.strip()
        try:
            mem_mib = float(mem_str)
        except ValueError:
            continue
        if mem_mib > 0:
            gpus.append((name, mem_mib / 1024.0))

    if not gpus:
        return None

    notes: list[str] = []
    if len(gpus) == 1:
        name, vram = gpus[0]
        return name, round(vram, 1), notes

    total_vram = round(sum(v for _, v in gpus), 1)
    unique_names = {n for n, _ in gpus}
    if len(unique_names) == 1:
        gpu_label = f"{len(gpus)}x {gpus[0][0]}"
    else:
        gpu_label = f"{gpus[0][0]} (+{len(gpus) - 1} more)"
    details = ", ".join(f"{n} ({v:.1f}GB)" for n, v in gpus)
    notes.append(f"Multi-GPU detected ({details}); reporting combined {total_vram:.1f}GB VRAM.")
    return gpu_label, total_vram, notes


def _detect_gpu_nvidia() -> tuple[str, float, list[str]] | None:
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return None
    return _parse_nvidia_smi_output(out)


def _detect_gpu_amd_linux(drm_root: Path = Path("/sys/class/drm")) -> tuple[str, float, list[str]] | None:
    """Inspect Linux AMD GPU VRAM via sysfs or `rocm-smi`."""
    best_vram_gb = 0.0
    best_name = "AMD Radeon GPU"
    notes: list[str] = []

    if drm_root.is_dir():
        try:
            cards = sorted(drm_root.glob("card*/device/mem_info_vram_total"))
        except OSError:
            cards = []
        for vram_file in cards:
            try:
                raw_bytes = int(vram_file.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue
            vram_gb = round(raw_bytes / (1024.0**3), 1)
            if vram_gb > best_vram_gb:
                best_vram_gb = vram_gb
                dev_dir = vram_file.parent
                prod_file = dev_dir / "product_name"
                if prod_file.is_file():
                    try:
                        pname = prod_file.read_text(encoding="utf-8", errors="replace").strip()
                        if pname:
                            best_name = pname
                    except OSError:
                        pass

    if best_vram_gb >= 1.0:
        return best_name, best_vram_gb, notes

    rocm_out = _run_cmd(["rocm-smi", "--showmeminfo", "vram"])
    if rocm_out:
        matches = re.findall(r"VRAM Total Memory \(B\):\s*(\d+)", rocm_out)
        if matches:
            total_b = max(int(m) for m in matches)
            vram_gb = round(total_b / (1024.0**3), 1)
            if vram_gb >= 1.0:
                return "AMD ROCm GPU", vram_gb, notes

    return None


def _detect_gpu_windows_cim() -> tuple[str, float, GpuVendor, list[str]] | None:
    """Fallback Windows GPU detection via `Get-CimInstance Win32_VideoController`."""
    out = _run_cmd(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress",
        ]
    )
    if not out:
        return None
    try:
        parsed = json.loads(out)
    except ValueError:
        return None

    items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
    best_name = ""
    best_bytes = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        raw_ram = item.get("AdapterRAM")
        ram_bytes = int(raw_ram) if isinstance(raw_ram, (int, float)) and raw_ram > 0 else 0
        if ram_bytes > best_bytes and "microsoft basic" not in name.lower():
            best_bytes = ram_bytes
            best_name = name

    if best_bytes <= 0 or not best_name:
        return None

    vram_gb = round(best_bytes / (1024.0**3), 1)
    lower = best_name.lower()
    vendor: GpuVendor = "unknown"
    if "nvidia" in lower:
        vendor = "nvidia"
    elif "amd" in lower or "radeon" in lower:
        vendor = "amd"
    elif "intel" in lower or "arc" in lower:
        vendor = "intel"

    notes: list[str] = []
    # Win32_VideoController.AdapterRAM is a 32-bit unsigned int (caps near 4 GiB).
    if best_bytes >= 4_290_000_000:
        notes.append(
            "Windows WMI AdapterRAM caps at 4 GB for non-NVIDIA GPUs; pass `--vram <GB>` "
            "explicitly if your GPU has more VRAM."
        )
    return best_name, vram_gb, vendor, notes


def _detect_gpu(
    system: str,
    machine: str,
    cpu_name: str,
    ram_total_gb: float,
) -> tuple[str, float, GpuVendor, bool, list[str]]:
    """Detect (gpu_name, vram_gb, gpu_vendor, is_unified_memory, notes)."""
    # 1. NVIDIA (works identically on Linux and Windows)
    if system in ("Linux", "Windows"):
        nv = _detect_gpu_nvidia()
        if nv is not None:
            return nv[0], nv[1], "nvidia", False, nv[2]

    # 2. Apple Silicon unified memory (macOS arm64)
    if system == "Darwin" and machine.lower() in ("arm64", "aarch64"):
        unified_vram = round(ram_total_gb * 0.75, 1)
        chip = cpu_name if "apple" in cpu_name.lower() else "Apple Silicon"
        gpu_label = f"{chip} Unified Memory ({ram_total_gb:.0f}GB RAM)"
        notes = [
            f"Apple Silicon unified memory: ~75% ({unified_vram:.1f}GB) usable as Metal GPU memory."
        ]
        return gpu_label, unified_vram, "apple", True, notes

    # 3. Linux AMD ROCm / sysfs
    if system == "Linux":
        amd = _detect_gpu_amd_linux()
        if amd is not None:
            return amd[0], amd[1], "amd", False, amd[2]

    # 4. Windows WMI/CIM fallback
    if system == "Windows":
        win_gpu = _detect_gpu_windows_cim()
        if win_gpu is not None:
            return win_gpu[0], win_gpu[1], win_gpu[2], False, win_gpu[3]

    # 5. CPU-only fallback
    return (
        "CPU only (no discrete GPU detected)",
        0.0,
        "cpu",
        False,
        ["No discrete GPU detected; planning CPU-only inference in system RAM."],
    )


def scan_hardware() -> DetectedHardware:
    """Detect local OS, CPU, RAM, and GPU/VRAM using stdlib + OS utilities only."""
    system = platform.system()
    machine = platform.machine()
    os_label = "macOS" if system == "Darwin" else (system or "Unknown")

    cpu_name, cpu_cores, rec_threads = _detect_cpu(system)
    ram_total_gb, ram_avail_gb, ram_notes = _detect_ram(system)
    gpu_name, vram_gb, gpu_vendor, is_unified, gpu_notes = _detect_gpu(
        system, machine, cpu_name, ram_total_gb
    )

    return DetectedHardware(
        os_name=os_label,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        recommended_threads=rec_threads,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_avail_gb,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        gpu_vendor=gpu_vendor,
        is_unified_memory=is_unified,
        detection_notes=[*ram_notes, *gpu_notes],
    )


def _classify_model(
    profile: ModelProfile,
    hw: HardwareProfile,
    plan: LaunchPlan,
    *,
    n_ctx: int,
    kv_quant: str,
) -> tuple[FitTier, str]:
    """Classify a model's fit tier and craft a concise summary string."""
    if hw.vram_gb <= 0.0:
        ram_margin = hw.ram_gb - plan.estimated_ram_gb
        if plan.fits_ram and ram_margin >= 1.5:
            return (
                "cpu_only",
                f"CPU RAM ({plan.estimated_ram_gb:.1f}GB/{hw.ram_gb:.0f}GB, ~{profile.active_params_b:.1f}B active)",
            )
        if plan.fits_ram or (
            plan_launch(profile, hardware=hw, n_ctx=min(n_ctx, 8192), kv_quant="f16").fits_ram
        ):
            return (
                "tight",
                f"Tight in {hw.ram_gb:.0f}GB RAM (try --ctx 8192)",
            )
        return (
            "too_large",
            f"Needs ~{plan.estimated_ram_gb:.1f}GB RAM (have {hw.ram_gb:.0f}GB)",
        )

    # Discrete GPU or Apple Silicon unified memory
    if (
        plan.fits_vram
        and plan.n_gpu_layers == 99
        and plan.n_cpu_moe == 0
        and not plan.use_override_tensor
    ):
        if plan.vram_headroom_gb >= 0.4:
            return (
                "blazing",
                f"100% VRAM ({plan.estimated_vram_gb:.1f}GB/{hw.vram_gb:.0f}GB, {plan.vram_headroom_gb:.1f}GB free)",
            )
        return (
            "tight",
            f"Tight 100% VRAM ({plan.estimated_vram_gb:.1f}GB/{hw.vram_gb:.0f}GB — try q4_0 KV)",
        )

    if profile.is_moe and plan.fits_vram and plan.fits_ram:
        ram_margin = hw.ram_gb - plan.estimated_ram_gb
        if plan.vram_headroom_gb >= 0.3 and ram_margin >= 2.0:
            if plan.use_override_tensor:
                return (
                    "fast_moe",
                    f"MoE -ot CPU experts ({plan.estimated_vram_gb:.1f}GB VRAM + {plan.estimated_ram_gb:.1f}GB RAM)",
                )
            return (
                "fast_moe",
                f"MoE --n-cpu-moe {plan.n_cpu_moe} ({plan.gpu_moe_layers}/{plan.total_moe_layers} layers in VRAM)",
            )
        return (
            "tight",
            f"Tight MoE fit ({plan.estimated_vram_gb:.1f}GB VRAM + {plan.estimated_ram_gb:.1f}GB RAM)",
        )

    # Dense model partially split across PCIe (works, but noticeably slower than 100% VRAM / MoE)
    if not profile.is_moe and plan.fits_vram and plan.fits_ram and plan.n_gpu_layers > 0:
        return (
            "tight",
            f"Partial PCIe split ({plan.n_gpu_layers}/{profile.num_layers} layers on GPU — slower)",
        )

    # Check whether a tighter context/KV quant rescues the model on this machine
    tighter_ctx = min(n_ctx, 8192)
    tighter_plan = plan_launch(
        profile,
        hardware=hw,
        n_ctx=tighter_ctx,
        kv_quant="q4_0",
        override_all_experts=profile.is_moe,
    )
    if tighter_plan.fits_vram and tighter_plan.fits_ram:
        return (
            "tight",
            f"Fits with --ctx {tighter_ctx} --kv q4_0 ({tighter_plan.estimated_vram_gb:.1f}GB VRAM + {tighter_plan.estimated_ram_gb:.1f}GB RAM)",
        )

    if not plan.fits_ram:
        return (
            "too_large",
            f"Needs ~{plan.estimated_ram_gb:.1f}GB RAM (have {hw.ram_gb:.0f}GB)",
        )
    return (
        "too_large",
        f"Needs ~{plan.estimated_vram_gb:.1f}GB VRAM (have {hw.vram_gb:.0f}GB)",
    )


def recommend_models(
    hw: HardwareProfile,
    *,
    n_ctx: int = 16384,
    kv_quant: str = "q8_0",
) -> list[ModelRecommendation]:
    """Evaluate all curated models for ANY hardware profile and return best-fit first."""
    recommendations: list[ModelRecommendation] = []

    for profile in list_profiles():
        plan = plan_launch(profile, hardware=hw, n_ctx=n_ctx, kv_quant=kv_quant)
        tier, summary = _classify_model(profile, hw, plan, n_ctx=n_ctx, kv_quant=kv_quant)
        recommendations.append(
            ModelRecommendation(
                profile=profile,
                tier=tier,
                fit_label=_TIER_LABELS[tier],
                est_vram_gb=plan.estimated_vram_gb,
                est_ram_gb=plan.estimated_ram_gb,
                cpu_moe_layers=plan.n_cpu_moe,
                launch_plan=plan,
                summary=summary,
            )
        )

    def _sort_key(rec: ModelRecommendation) -> tuple[int, int, float, float]:
        tier_rank = _TIER_SORT_ORDER[rec.tier]
        if rec.tier == "cpu_only":
            # On CPU-only machines, low active-param models (<=9.5B active, incl. 3B-active MoEs)
            # are dramatically faster than 14B dense models.
            fast_on_cpu = 0 if rec.profile.active_params_b <= 9.5 else 1
            return (tier_rank, fast_on_cpu, -rec.profile.total_params_b, rec.profile.active_params_b)
        return (tier_rank, 0, -rec.profile.total_params_b, -float(rec.profile.recommended_ctx))

    recommendations.sort(key=_sort_key)
    return recommendations


__all__ = [
    "DetectedHardware",
    "FitTier",
    "GpuVendor",
    "ModelRecommendation",
    "compute_recommended_threads",
    "recommend_models",
    "scan_hardware",
]
