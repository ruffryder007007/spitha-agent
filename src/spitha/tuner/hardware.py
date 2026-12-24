"""Hardware profiles, curated local LLM profiles, and RTX 4070 SUPER VRAM/MoE launch planner."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Bytes per KV-cache element (including quantization block scale overhead).
# Q8_0: 34 bytes / 32 elements = 1.0625 B/elem
# Q4_0: 18 bytes / 32 elements = 0.5625 B/elem
KV_QUANT_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

DEFAULT_COMPUTE_BUFFER_GB = 0.90
DEFAULT_SAFETY_MARGIN_GB = 0.70
DEFAULT_RAM_OVERHEAD_GB = 0.50
OVERRIDE_ALL_EXPERTS_EXPR = ".ffn_.*_exps.=CPU"


@dataclass(slots=True, frozen=True)
class HardwareProfile:
    """Target machine hardware profile for llama-server planning."""

    name: str
    vram_gb: float
    ram_gb: float
    cpu_threads: int
    gpu_name: str


RTX_4070_SUPER_64GB = HardwareProfile(
    name="rtx-4070-super-64gb",
    vram_gb=12.0,
    ram_gb=64.0,
    cpu_threads=8,
    gpu_name="NVIDIA RTX 4070 SUPER 12GB",
)


def custom_hardware(
    vram_gb: float,
    ram_gb: float,
    cpu_threads: int = 8,
    gpu_name: str = "Custom GPU",
    name: str = "custom",
) -> HardwareProfile:
    """Create a validated custom HardwareProfile."""
    if vram_gb <= 0:
        raise ValueError(f"vram_gb must be positive, got {vram_gb}")
    if ram_gb <= 0:
        raise ValueError(f"ram_gb must be positive, got {ram_gb}")
    if cpu_threads <= 0:
        raise ValueError(f"cpu_threads must be positive, got {cpu_threads}")
    return HardwareProfile(
        name=name,
        vram_gb=float(vram_gb),
        ram_gb=float(ram_gb),
        cpu_threads=int(cpu_threads),
        gpu_name=gpu_name,
    )


@dataclass(slots=True, frozen=True)
class ModelProfile:
    """Architectural and size metadata for a local GGUF model."""

    key: str
    display_name: str
    architecture: str
    is_moe: bool
    total_params_b: float
    active_params_b: float
    num_layers: int
    num_experts: int
    num_active_experts: int
    kv_heads: int
    head_dim: int
    default_quant: str
    file_size_gb: float
    non_expert_gb: float
    expert_total_gb: float
    moe_layers: int
    hf_repo: str
    default_filename: str
    recommended_ctx: int = 16384
    notes: str = ""
    quant_sizes_gb: dict[str, float] = field(default_factory=dict)
    attention_layers: int | None = None

    @property
    def kv_cache_layers(self) -> int:
        """Number of transformer layers that allocate a standard KV cache."""
        if self.attention_layers is not None and self.attention_layers > 0:
            return self.attention_layers
        return self.num_layers

    @property
    def expert_gb_per_layer(self) -> float:
        """Average routed MoE expert weight size per MoE layer in GiB."""
        if not self.is_moe or self.moe_layers <= 0:
            return 0.0
        return self.expert_total_gb / self.moe_layers


MODEL_PROFILES: dict[str, ModelProfile] = {
    "qwen3-30b-a3b": ModelProfile(
        key="qwen3-30b-a3b",
        display_name="Qwen3-30B-A3B (MoE)",
        architecture="qwen3moe",
        is_moe=True,
        total_params_b=30.5,
        active_params_b=3.3,
        num_layers=48,
        num_experts=128,
        num_active_experts=8,
        kv_heads=4,
        head_dim=128,
        default_quant="Q4_K_M",
        file_size_gb=18.5,
        non_expert_gb=2.2,
        expert_total_gb=16.3,
        moe_layers=48,
        hf_repo="unsloth/Qwen3-30B-A3B-GGUF",
        default_filename="Qwen3-30B-A3B-Q4_K_M.gguf",
        recommended_ctx=16384,
        notes=(
            "Top general-purpose 30B MoE (~3.3B active). Use Q4_K_M (~18.5GB) or "
            "IQ4_XS (~16.5GB) to keep ~21-26 MoE expert layers in 12GB VRAM."
        ),
        quant_sizes_gb={"Q4_K_M": 18.5, "IQ4_XS": 16.5, "Q4_K_S": 17.5, "Q3_K_M": 14.8},
    ),
    "qwen3-coder-30b-a3b": ModelProfile(
        key="qwen3-coder-30b-a3b",
        display_name="Qwen3-Coder-30B-A3B-Instruct (MoE)",
        architecture="qwen3moe",
        is_moe=True,
        total_params_b=30.5,
        active_params_b=3.3,
        num_layers=48,
        num_experts=128,
        num_active_experts=8,
        kv_heads=4,
        head_dim=128,
        default_quant="Q4_K_M",
        file_size_gb=18.5,
        non_expert_gb=2.2,
        expert_total_gb=16.3,
        moe_layers=48,
        hf_repo="unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        default_filename="Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
        recommended_ctx=32768,
        notes=(
            "Best coding & tool-calling 30B MoE for RTX 4070 SUPER 12GB + 64GB DDR5. "
            "Tiny 4-KV-head GQA keeps 16k-32k context under 1.6GB with q8_0 KV."
        ),
        quant_sizes_gb={"Q4_K_M": 18.5, "IQ4_XS": 16.5, "Q4_K_S": 17.5, "Q3_K_M": 14.8},
    ),
    "gpt-oss-20b": ModelProfile(
        key="gpt-oss-20b",
        display_name="GPT-OSS-20B (MoE)",
        architecture="gpt-oss",
        is_moe=True,
        total_params_b=20.9,
        active_params_b=3.6,
        num_layers=24,
        num_experts=32,
        num_active_experts=4,
        kv_heads=8,
        head_dim=64,
        default_quant="MXFP4",
        file_size_gb=12.5,
        non_expert_gb=2.1,
        expert_total_gb=10.4,
        moe_layers=24,
        hf_repo="unsloth/gpt-oss-20b-GGUF",
        default_filename="gpt-oss-20b-MXFP4.gguf",
        recommended_ctx=16384,
        notes=(
            "Ultra-fast 20B MoE (~3.6B active) in native MXFP4 (~12.5GB). "
            "Nearly fits in 12GB VRAM — only a handful of expert layers spill to DDR5."
        ),
        quant_sizes_gb={"MXFP4": 12.5, "Q4_K_M": 12.8, "Q4_K_S": 12.1},
    ),
    "nemotron-30b-a3b": ModelProfile(
        key="nemotron-30b-a3b",
        display_name="Nemotron-3-Nano-30B-A3B (Hybrid MoE)",
        architecture="nemotron_h_moe",
        is_moe=True,
        total_params_b=30.0,
        active_params_b=3.5,
        num_layers=52,
        num_experts=128,
        num_active_experts=6,
        kv_heads=2,
        head_dim=128,
        default_quant="Q4_K_M",
        file_size_gb=18.2,
        non_expert_gb=3.2,
        expert_total_gb=15.0,
        moe_layers=23,
        hf_repo="unsloth/Nemotron-3-Nano-30B-A3B-GGUF",
        default_filename="Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf",
        recommended_ctx=32768,
        notes=(
            "Hybrid Mamba-Transformer 30B MoE (~3.5B active) with ultra-small KV footprint "
            "for long-context agent workflows."
        ),
        quant_sizes_gb={"Q4_K_M": 18.2, "IQ4_XS": 16.2},
    ),
    "qwen3-14b": ModelProfile(
        key="qwen3-14b",
        display_name="Qwen3-14B (Dense, 100% VRAM)",
        architecture="qwen3",
        is_moe=False,
        total_params_b=14.8,
        active_params_b=14.8,
        num_layers=40,
        num_experts=0,
        num_active_experts=0,
        kv_heads=8,
        head_dim=128,
        default_quant="Q4_K_M",
        file_size_gb=9.0,
        non_expert_gb=9.0,
        expert_total_gb=0.0,
        moe_layers=0,
        hf_repo="unsloth/Qwen3-14B-GGUF",
        default_filename="Qwen3-14B-Q4_K_M.gguf",
        recommended_ctx=16384,
        notes=(
            "Strongest dense model that fits 100% inside 12GB VRAM with Q4_K_M + q8_0 KV. "
            "Zero CPU offload needed."
        ),
        quant_sizes_gb={"Q4_K_M": 9.0, "IQ4_XS": 8.1},
    ),
    "glm-4-9b": ModelProfile(
        key="glm-4-9b",
        display_name="GLM-4-9B-0414 (Dense, 100% VRAM)",
        architecture="glm4",
        is_moe=False,
        total_params_b=9.4,
        active_params_b=9.4,
        num_layers=40,
        num_experts=0,
        num_active_experts=0,
        kv_heads=2,
        head_dim=128,
        default_quant="Q4_K_M",
        file_size_gb=5.8,
        non_expert_gb=5.8,
        expert_total_gb=0.0,
        moe_layers=0,
        hf_repo="unsloth/GLM-4-9B-0414-GGUF",
        default_filename="GLM-4-9B-0414-Q4_K_M.gguf",
        recommended_ctx=32768,
        notes=(
            "Fast 9B dense model with only 2 KV heads — 100% VRAM with huge 32k+ context headroom."
        ),
        quant_sizes_gb={"Q4_K_M": 5.8, "Q6_K": 7.6},
    ),
    "qwen3-8b": ModelProfile(
        key="qwen3-8b",
        display_name="Qwen3-8B (Dense, 100% VRAM)",
        architecture="qwen3",
        is_moe=False,
        total_params_b=8.2,
        active_params_b=8.2,
        num_layers=36,
        num_experts=0,
        num_active_experts=0,
        kv_heads=8,
        head_dim=128,
        default_quant="Q4_K_M",
        file_size_gb=5.0,
        non_expert_gb=5.0,
        expert_total_gb=0.0,
        moe_layers=0,
        hf_repo="unsloth/Qwen3-8B-GGUF",
        default_filename="Qwen3-8B-Q4_K_M.gguf",
        recommended_ctx=32768,
        notes=(
            "Blazing-fast 8B dense model (~100+ tok/s on RTX 4070 SUPER) with 5GB VRAM headroom."
        ),
        quant_sizes_gb={"Q4_K_M": 5.0, "Q6_K": 6.7, "Q8_0": 8.7},
    ),
}


def list_profiles() -> list[ModelProfile]:
    """Return all curated ModelProfiles in display order."""
    return list(MODEL_PROFILES.values())


def get_profile(name: str) -> ModelProfile:
    """Look up a curated ModelProfile by slug (case-insensitive)."""
    normalized = name.strip().lower()
    if normalized in MODEL_PROFILES:
        return MODEL_PROFILES[normalized]
    available = ", ".join(MODEL_PROFILES.keys())
    raise ValueError(f"Unknown model profile {name!r}. Available profiles: {available}")


def estimate_kv_cache_gb(
    num_layers: int,
    kv_heads: int,
    head_dim: int,
    n_ctx: int,
    kv_quant: str = "q8_0",
    n_parallel: int = 1,
) -> float:
    """Estimate KV cache VRAM usage in GiB for llama.cpp with Flash Attention.

    Formula: 2 (K & V) * num_layers * kv_heads * head_dim * n_ctx * n_parallel * bytes_per_elem.
    """
    q_key = kv_quant.strip().lower()
    if q_key not in KV_QUANT_BYTES_PER_ELEM:
        supported = ", ".join(sorted(KV_QUANT_BYTES_PER_ELEM))
        raise ValueError(f"Unsupported kv_quant {kv_quant!r}. Supported: {supported}")
    if num_layers <= 0 or kv_heads <= 0 or head_dim <= 0 or n_ctx <= 0 or n_parallel <= 0:
        raise ValueError("KV cache dimensions (layers, kv_heads, head_dim, n_ctx, n_parallel) must be > 0")

    bytes_per_elem = KV_QUANT_BYTES_PER_ELEM[q_key]
    total_elements = 2 * num_layers * kv_heads * head_dim * n_ctx * n_parallel
    total_bytes = total_elements * bytes_per_elem
    return total_bytes / (1024.0**3)


@dataclass(slots=True)
class LaunchPlan:
    """Computed VRAM/RAM budget and optimal llama-server launch parameters."""

    model_name: str
    model_path: str
    profile: ModelProfile
    hardware: HardwareProfile
    is_moe: bool
    n_ctx: int
    kv_quant: str
    host: str
    port: int
    n_gpu_layers: int
    n_cpu_moe: int
    total_moe_layers: int
    gpu_moe_layers: int
    use_override_tensor: bool
    override_tensor_expr: str | None
    flash_attn: bool
    n_parallel: int
    cache_reuse: int
    jinja: bool
    batch_size: int
    ubatch_size: int
    threads: int
    metrics: bool
    slots: bool
    estimated_vram_gb: float
    estimated_ram_gb: float
    estimated_kv_cache_gb: float
    non_expert_vram_gb: float
    expert_vram_gb: float
    compute_buffer_gb: float
    vram_headroom_gb: float
    fits_vram: bool
    fits_ram: bool
    hf_spec: str | None = None
    warnings: list[str] = field(default_factory=list)
    explanation: str = ""


def _resolve_model_input(
    model_profile_or_gguf: ModelProfile | str | Path | Any,
    model_path_override: str | Path | None = None,
) -> tuple[ModelProfile, str]:
    """Resolve a ModelProfile, GGUFInfo, profile slug, or .gguf file path."""
    if isinstance(model_profile_or_gguf, ModelProfile):
        profile = model_profile_or_gguf
        resolved_path = (
            str(model_path_override) if model_path_override is not None else profile.default_filename
        )
        return profile, resolved_path

    # Duck-type GGUFInfo without creating a circular import.
    if hasattr(model_profile_or_gguf, "to_model_profile") and callable(
        model_profile_or_gguf.to_model_profile
    ):
        profile = model_profile_or_gguf.to_model_profile()
        resolved_path = (
            str(model_path_override)
            if model_path_override is not None
            else str(getattr(model_profile_or_gguf, "path", profile.default_filename))
        )
        return profile, resolved_path

    raw_str = str(model_profile_or_gguf).strip()
    if raw_str.lower() in MODEL_PROFILES:
        profile = MODEL_PROFILES[raw_str.lower()]
        resolved_path = (
            str(model_path_override) if model_path_override is not None else profile.default_filename
        )
        return profile, resolved_path

    candidate_path = Path(raw_str)
    if candidate_path.is_file():
        from spitha.tuner.launcher import inspect_gguf

        info = inspect_gguf(candidate_path)
        profile = info.to_model_profile()
        resolved_path = str(model_path_override) if model_path_override is not None else str(candidate_path)
        return profile, resolved_path

    available = ", ".join(MODEL_PROFILES.keys())
    raise ValueError(
        f"Could not resolve {model_profile_or_gguf!r} as a curated profile or existing .gguf file. "
        f"Available profiles: {available}"
    )


def plan_launch(
    model_profile_or_gguf: ModelProfile | str | Path | Any,
    hardware: HardwareProfile = RTX_4070_SUPER_64GB,
    n_ctx: int = 16384,
    kv_quant: str = "q8_0",
    host: str = "0.0.0.0",
    port: int = 8080,
    *,
    safety_margin_gb: float = DEFAULT_SAFETY_MARGIN_GB,
    compute_buffer_gb: float = DEFAULT_COMPUTE_BUFFER_GB,
    override_all_experts: bool = False,
    model_path: str | Path | None = None,
    hf_spec: str | None = None,
) -> LaunchPlan:
    """Compute an exact VRAM/RAM budget and optimal llama-server launch plan.

    Always configures llama-server for single-agent low-latency KV reuse:
    `-ngl 99`, `-fa on`, `-ctk <kv_quant>`, `-ctv <kv_quant>`, `-np 1`,
    `--cache-reuse 256`, `--jinja`, `--batch-size 2048`, `--ubatch-size 512`,
    `--metrics`, `--slots`, and optimal `--n-cpu-moe <N>` (or `-ot ".ffn_.*_exps.=CPU"`
    when VRAM is tight or requested).
    """
    if n_ctx <= 0:
        raise ValueError(f"n_ctx must be positive, got {n_ctx}")
    if not (1 <= port <= 65535):
        raise ValueError(f"port must be in 1..65535, got {port}")

    kv_quant_norm = kv_quant.strip().lower()
    profile, resolved_model_path = _resolve_model_input(
        model_profile_or_gguf, model_path_override=model_path
    )

    kv_gb = estimate_kv_cache_gb(
        num_layers=profile.kv_cache_layers,
        kv_heads=profile.kv_heads,
        head_dim=profile.head_dim,
        n_ctx=n_ctx,
        kv_quant=kv_quant_norm,
        n_parallel=1,
    )

    usable_vram_gb = max(0.0, hardware.vram_gb - safety_margin_gb)
    warnings: list[str] = []

    n_gpu_layers = 99
    n_cpu_moe = 0
    total_moe_layers = profile.moe_layers if profile.is_moe else 0
    gpu_moe_layers = 0
    use_override_tensor = False
    override_tensor_expr: str | None = None
    non_expert_vram_gb = profile.non_expert_gb
    expert_vram_gb = 0.0

    if profile.is_moe and total_moe_layers > 0:
        fixed_vram_gb = profile.non_expert_gb + kv_gb + compute_buffer_gb
        remaining_for_experts_gb = usable_vram_gb - fixed_vram_gb
        per_layer_gb = profile.expert_gb_per_layer

        if override_all_experts or remaining_for_experts_gb < per_layer_gb:
            # Keep attention, shared experts, embeddings, output head, and KV cache in VRAM;
            # offload all routed MoE experts to DDR5 via tensor override.
            use_override_tensor = True
            override_tensor_expr = OVERRIDE_ALL_EXPERTS_EXPR
            gpu_moe_layers = 0
            n_cpu_moe = total_moe_layers
            expert_vram_gb = 0.0
            estimated_vram_gb = fixed_vram_gb
            estimated_ram_gb = profile.expert_total_gb + DEFAULT_RAM_OVERHEAD_GB
            if not override_all_experts and remaining_for_experts_gb < per_layer_gb:
                warnings.append(
                    f"Tight VRAM at n_ctx={n_ctx} ({kv_quant_norm} KV): switched to "
                    f'-ot "{OVERRIDE_ALL_EXPERTS_EXPR}" to keep attention & KV cache safely in VRAM.'
                )
        else:
            gpu_moe_layers = min(total_moe_layers, int(remaining_for_experts_gb // per_layer_gb))
            n_cpu_moe = total_moe_layers - gpu_moe_layers
            expert_vram_gb = gpu_moe_layers * per_layer_gb
            estimated_vram_gb = fixed_vram_gb + expert_vram_gb
            offloaded_gb = n_cpu_moe * per_layer_gb
            estimated_ram_gb = offloaded_gb + DEFAULT_RAM_OVERHEAD_GB
    else:
        # Dense model: aim for 100% VRAM residency; fall back to partial -ngl if larger than VRAM.
        total_dense_vram = profile.file_size_gb + kv_gb + compute_buffer_gb
        if total_dense_vram <= usable_vram_gb:
            n_gpu_layers = 99
            non_expert_vram_gb = profile.file_size_gb
            estimated_vram_gb = total_dense_vram
            estimated_ram_gb = DEFAULT_RAM_OVERHEAD_GB
        else:
            # Reserve ~12% for embeddings/output head and split remaining transformer blocks.
            embed_gb = min(1.5, profile.file_size_gb * 0.12)
            layer_weights_gb = max(0.0, profile.file_size_gb - embed_gb)
            per_layer_gb = layer_weights_gb / max(1, profile.num_layers)
            avail_for_layers = usable_vram_gb - kv_gb - compute_buffer_gb - embed_gb
            fit_layers = max(0, min(profile.num_layers, int(avail_for_layers // per_layer_gb)))
            n_gpu_layers = fit_layers
            non_expert_vram_gb = embed_gb + fit_layers * per_layer_gb
            estimated_vram_gb = non_expert_vram_gb + kv_gb + compute_buffer_gb
            offloaded_layers = profile.num_layers - fit_layers
            estimated_ram_gb = offloaded_layers * per_layer_gb + DEFAULT_RAM_OVERHEAD_GB
            warnings.append(
                f"Dense model ({profile.file_size_gb:.1f} GB) exceeds {hardware.vram_gb:.1f} GB VRAM; "
                f"splitting {fit_layers}/{profile.num_layers} layers across PCIe will reduce tok/s. "
                "Prefer a 30B MoE (--n-cpu-moe) or a smaller dense quant/model."
            )

    vram_headroom_gb = hardware.vram_gb - estimated_vram_gb
    fits_vram = estimated_vram_gb <= hardware.vram_gb
    fits_ram = estimated_ram_gb <= hardware.ram_gb

    if not fits_vram:
        warnings.append(
            f"Estimated VRAM ({estimated_vram_gb:.2f} GB) exceeds {hardware.vram_gb:.1f} GB! "
            "Reduce --ctx, switch KV cache to q4_0 (-ctk q4_0 -ctv q4_0), or use IQ4_XS quantization."
        )
    elif vram_headroom_gb < 0.5:
        warnings.append(
            f"Low VRAM safety headroom ({vram_headroom_gb:.2f} GB). Close GPU-heavy apps or "
            "switch KV cache to q4_0 / increase --n-cpu-moe by 1-2 layers if CUDA OOM occurs."
        )

    if not fits_ram:
        warnings.append(
            f"Estimated host RAM ({estimated_ram_gb:.2f} GB) exceeds {hardware.ram_gb:.1f} GB!"
        )

    explanation = _build_explanation(
        profile=profile,
        hardware=hardware,
        n_ctx=n_ctx,
        kv_quant=kv_quant_norm,
        kv_gb=kv_gb,
        estimated_vram_gb=estimated_vram_gb,
        estimated_ram_gb=estimated_ram_gb,
        vram_headroom_gb=vram_headroom_gb,
        n_cpu_moe=n_cpu_moe,
        gpu_moe_layers=gpu_moe_layers,
        total_moe_layers=total_moe_layers,
        use_override_tensor=use_override_tensor,
    )

    return LaunchPlan(
        model_name=profile.display_name,
        model_path=resolved_model_path,
        profile=profile,
        hardware=hardware,
        is_moe=profile.is_moe,
        n_ctx=n_ctx,
        kv_quant=kv_quant_norm,
        host=host,
        port=port,
        n_gpu_layers=n_gpu_layers,
        n_cpu_moe=n_cpu_moe,
        total_moe_layers=total_moe_layers,
        gpu_moe_layers=gpu_moe_layers,
        use_override_tensor=use_override_tensor,
        override_tensor_expr=override_tensor_expr,
        flash_attn=True,
        n_parallel=1,
        cache_reuse=256,
        jinja=True,
        batch_size=2048,
        ubatch_size=512,
        threads=hardware.cpu_threads,
        metrics=True,
        slots=True,
        estimated_vram_gb=round(estimated_vram_gb, 2),
        estimated_ram_gb=round(estimated_ram_gb, 2),
        estimated_kv_cache_gb=round(kv_gb, 2),
        non_expert_vram_gb=round(non_expert_vram_gb, 2),
        expert_vram_gb=round(expert_vram_gb, 2),
        compute_buffer_gb=round(compute_buffer_gb, 2),
        vram_headroom_gb=round(vram_headroom_gb, 2),
        fits_vram=fits_vram,
        fits_ram=fits_ram,
        hf_spec=hf_spec,
        warnings=warnings,
        explanation=explanation,
    )


def _build_explanation(
    *,
    profile: ModelProfile,
    hardware: HardwareProfile,
    n_ctx: int,
    kv_quant: str,
    kv_gb: float,
    estimated_vram_gb: float,
    estimated_ram_gb: float,
    vram_headroom_gb: float,
    n_cpu_moe: int,
    gpu_moe_layers: int,
    total_moe_layers: int,
    use_override_tensor: bool,
) -> str:
    """Generate a clear, human-readable explanation of why these flags maximize speed."""
    lines: list[str] = [
        f"Target: {hardware.gpu_name} ({hardware.vram_gb:.0f}GB VRAM) + "
        f"{hardware.ram_gb:.0f}GB RAM ({hardware.cpu_threads} threads).",
        f"Budget: ~{estimated_vram_gb:.2f}GB VRAM used ({vram_headroom_gb:.2f}GB headroom), "
        f"~{kv_gb:.2f}GB KV cache ({kv_quant} @ {n_ctx:,} ctx), ~{estimated_ram_gb:.2f}GB RAM.",
    ]
    if profile.is_moe:
        if use_override_tensor:
            lines.append(
                f'MoE strategy: `-ngl 99 -ot "{OVERRIDE_ALL_EXPERTS_EXPR}"` keeps all attention, '
                "embeddings, shared layers, and KV cache on GPU while routing all sparse MoE "
                f"experts ({profile.active_params_b:.1f}B active of {profile.total_params_b:.1f}B) "
                "from fast DDR5 RAM — ideal when VRAM is tight or at 32k+ context."
            )
        elif n_cpu_moe > 0:
            lines.append(
                f"MoE strategy: `-ngl 99 --n-cpu-moe {n_cpu_moe}` keeps attention, KV cache, and "
                f"{gpu_moe_layers}/{total_moe_layers} routed expert layers in fast GDDR6X VRAM, "
                f"spilling only {n_cpu_moe}/{total_moe_layers} sparse expert layers to DDR5. "
                f"Because only ~{profile.active_params_b:.1f}B params activate per token, decode "
                "stays fast! (For 32k+ ctx or tight VRAM, swap `--n-cpu-moe` for "
                f'`-ot "{OVERRIDE_ALL_EXPERTS_EXPR}"`.)'
            )
        else:
            lines.append(
                "MoE strategy: 100% of attention, KV cache, and all routed MoE expert layers fit "
                "inside VRAM (`-ngl 99`) for maximum decode throughput."
            )
    else:
        lines.append(
            "Dense strategy: `-ngl 99` keeps all transformer layers and KV cache in GPU VRAM "
            "for maximum GDDR6X bandwidth with zero PCIe traffic."
        )

    lines.append(
        f"Speed & KV flags: `-fa on -ctk {kv_quant} -ctv {kv_quant}` slashes KV cache VRAM with "
        "Flash Attention; `-np 1 --cache-reuse 256` dedicates 100% of context to your single "
        "agent slot and reuses unchanged prompt prefixes; `--batch-size 2048 --ubatch-size 512` "
        "accelerates prompt prefill; `--jinja --metrics --slots` enables native tool templates "
        "and Spitha telemetry."
    )
    return "\n".join(lines)


__all__ = [
    "DEFAULT_COMPUTE_BUFFER_GB",
    "DEFAULT_RAM_OVERHEAD_GB",
    "DEFAULT_SAFETY_MARGIN_GB",
    "HardwareProfile",
    "KV_QUANT_BYTES_PER_ELEM",
    "LaunchPlan",
    "MODEL_PROFILES",
    "ModelProfile",
    "OVERRIDE_ALL_EXPERTS_EXPR",
    "RTX_4070_SUPER_64GB",
    "custom_hardware",
    "estimate_kv_cache_gb",
    "get_profile",
    "list_profiles",
    "plan_launch",
]
