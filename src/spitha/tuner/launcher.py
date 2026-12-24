"""Pure-Python GGUF binary header inspector and llama-server command/script renderer."""

from __future__ import annotations

import io
import os
import shlex
import stat
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Literal

from spitha.tuner.hardware import (
    OVERRIDE_ALL_EXPERTS_EXPR,
    LaunchPlan,
    ModelProfile,
)

GGUF_MAGIC = b"GGUF"
GGUF_SUPPORTED_VERSIONS = (2, 3)

# GGUF metadata value types (https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    _GGUF_TYPE_UINT8: ("<B", 1),
    _GGUF_TYPE_INT8: ("<b", 1),
    _GGUF_TYPE_UINT16: ("<H", 2),
    _GGUF_TYPE_INT16: ("<h", 2),
    _GGUF_TYPE_UINT32: ("<I", 4),
    _GGUF_TYPE_INT32: ("<i", 4),
    _GGUF_TYPE_FLOAT32: ("<f", 4),
    _GGUF_TYPE_BOOL: ("<B", 1),
    _GGUF_TYPE_UINT64: ("<Q", 8),
    _GGUF_TYPE_INT64: ("<q", 8),
    _GGUF_TYPE_FLOAT64: ("<d", 8),
}

# Decode arrays up to 256 elements (covers per-layer head_count_kv arrays on hybrid models
# like Qwen3.5 / Nemotron-H / DeepSeek up to 256 layers) while skipping huge tokenizer arrays.
_MAX_DECODED_ARRAY_LEN = 256

# Common llama.cpp general.file_type enum names (subset of the most frequent GGUF quants).
_FILE_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    22: "IQ3_XXS",
    23: "IQ1_S",
    24: "IQ4_NL",
    25: "IQ3_S",
    26: "IQ3_M",
    27: "IQ2_S",
    28: "IQ2_M",
    29: "IQ4_XS",
    30: "IQ1_M",
    31: "BF16",
    36: "MXFP4",
}


class GGUFError(ValueError):
    """Raised when a file or buffer is not a valid or supported GGUF binary."""


class _GGUFTruncatedEOF(GGUFError):
    """Internal sentinel raised when a partial buffer hits EOF mid-KV-section."""


@dataclass(slots=True)
class GGUFInfo:
    """Metadata extracted directly from a GGUF binary header."""

    path: Path
    file_size_bytes: int
    file_size_gb: float
    version: int
    tensor_count: int
    kv_count: int
    architecture: str
    name: str
    block_count: int
    context_length: int
    embedding_length: int
    head_count: int
    head_count_kv: int
    key_length: int
    value_length: int
    expert_count: int = 0
    expert_used_count: int = 0
    expert_shared_count: int = 0
    leading_dense_block_count: int = 0
    attention_layers: int | None = None
    file_type: int | None = None
    quantization_version: int | None = None
    truncated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_moe(self) -> bool:
        """Whether this GGUF describes a Mixture-of-Experts model."""
        return self.expert_count > 0

    @property
    def quant_label(self) -> str:
        """Human-readable quantization label derived from file_type or filename."""
        if self.file_type is not None and self.file_type in _FILE_TYPE_NAMES:
            return _FILE_TYPE_NAMES[self.file_type]
        return "GGUF"

    def to_model_profile(self, *, quant_override: str | None = None) -> ModelProfile:
        """Convert inspected GGUF header metadata into a ModelProfile for launch planning."""
        size_gb = max(0.05, self.file_size_gb)
        layers = max(1, self.block_count)
        kv_heads = max(1, self.head_count_kv or self.head_count or 4)
        if self.key_length > 0:
            head_dim = self.key_length
        elif self.embedding_length > 0 and self.head_count > 0:
            head_dim = max(32, self.embedding_length // self.head_count)
        else:
            head_dim = 128

        arch_lower = (self.architecture or "unknown").lower()
        is_hybrid = (
            (self.attention_layers is not None and 0 < self.attention_layers < layers)
            or any(tag in arch_lower for tag in ("nemotron_h", "qwen3next", "qwen35", "jamba", "mamba", "hybrid"))
        )

        if self.is_moe:
            moe_layers = max(1, layers - max(0, self.leading_dense_block_count))
            # Estimate non-expert weights (embeddings + attention/SSM + shared experts + dense blocks + lm_head).
            if self.expert_count >= 64:
                base_non_expert_ratio = 0.13
            elif self.expert_count >= 16:
                base_non_expert_ratio = 0.18
            else:
                base_non_expert_ratio = 0.25

            # Adjust upwards for shared experts, leading dense layers, or hybrid SSM layers.
            if self.expert_shared_count > 0:
                base_non_expert_ratio += min(0.08, 0.03 * self.expert_shared_count)
            if self.leading_dense_block_count > 0:
                base_non_expert_ratio += min(0.12, (self.leading_dense_block_count / layers) * 0.4)
            if is_hybrid:
                base_non_expert_ratio += 0.05

            non_expert_ratio = min(0.45, base_non_expert_ratio)
            non_expert_gb = round(size_gb * non_expert_ratio, 3)
            expert_total_gb = round(max(0.0, size_gb - non_expert_gb), 3)

            est_total_b = round(size_gb / 0.60, 1)
            active_fraction = (
                (self.expert_used_count + max(1, self.expert_shared_count))
                / max(1, self.expert_count)
            )
            est_active_b = round(
                max(1.0, est_total_b * (non_expert_ratio + active_fraction * (1.0 - non_expert_ratio))),
                1,
            )
        else:
            non_expert_gb = round(size_gb, 3)
            expert_total_gb = 0.0
            moe_layers = 0
            est_total_b = round(size_gb / 0.60, 1)
            est_active_b = est_total_b

        slug = self.path.stem.lower().replace(" ", "-")
        rec_ctx = min(32768, self.context_length) if self.context_length > 0 else 16384
        quant_str = quant_override or self.quant_label

        return ModelProfile(
            key=slug,
            display_name=self.name or self.path.stem,
            architecture=self.architecture or "unknown",
            is_moe=self.is_moe,
            total_params_b=est_total_b,
            active_params_b=est_active_b,
            num_layers=layers,
            num_experts=self.expert_count,
            num_active_experts=self.expert_used_count,
            kv_heads=kv_heads,
            head_dim=head_dim,
            default_quant=quant_str,
            file_size_gb=round(size_gb, 3),
            non_expert_gb=non_expert_gb,
            expert_total_gb=expert_total_gb,
            moe_layers=moe_layers,
            hf_repo="",
            default_filename=str(self.path),
            recommended_ctx=rec_ctx,
            notes=f"Inspected directly from GGUF v{self.version} ({self.architecture}).",
            attention_layers=self.attention_layers,
        )


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise _GGUFTruncatedEOF(
            f"Unexpected EOF while reading GGUF header (wanted {n} bytes, got {len(data)})"
        )
    return data


def _advance_stream(fh: BinaryIO, n: int, buffer_len: int | None) -> None:
    if buffer_len is not None and fh.tell() + n > buffer_len:
        raise _GGUFTruncatedEOF(
            f"Seek of {n} bytes exceeds partial buffer length {buffer_len}"
        )
    fh.seek(n, os.SEEK_CUR)


def _read_gguf_string(fh: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > 64 * 1024 * 1024:
        raise GGUFError(f"Unreasonable GGUF string length: {length}")
    raw = _read_exact(fh, length)
    return raw.decode("utf-8", errors="replace")


def _skip_gguf_string(fh: BinaryIO, buffer_len: int | None) -> None:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > 64 * 1024 * 1024:
        raise GGUFError(f"Unreasonable GGUF string length: {length}")
    _advance_stream(fh, length, buffer_len)


def _read_gguf_value(
    fh: BinaryIO,
    vtype: int,
    *,
    skip: bool = False,
    buffer_len: int | None = None,
) -> Any:
    if vtype in _SCALAR_STRUCTS:
        fmt, size = _SCALAR_STRUCTS[vtype]
        if skip:
            _advance_stream(fh, size, buffer_len)
            return None
        (val,) = struct.unpack(fmt, _read_exact(fh, size))
        if vtype == _GGUF_TYPE_BOOL:
            return bool(val)
        return val

    if vtype == _GGUF_TYPE_STRING:
        if skip:
            _skip_gguf_string(fh, buffer_len)
            return None
        return _read_gguf_string(fh)

    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if skip or count > _MAX_DECODED_ARRAY_LEN:
            if elem_type in _SCALAR_STRUCTS:
                _, elem_size = _SCALAR_STRUCTS[elem_type]
                _advance_stream(fh, elem_size * count, buffer_len)
            else:
                for _ in range(count):
                    _read_gguf_value(fh, elem_type, skip=True, buffer_len=buffer_len)
            return f"<array[{count}]>"
        return [
            _read_gguf_value(fh, elem_type, skip=False, buffer_len=buffer_len)
            for _ in range(count)
        ]

    raise GGUFError(f"Unknown GGUF metadata value type: {vtype}")


def _parse_gguf_stream(
    fh: BinaryIO,
    *,
    path: Path,
    file_size_bytes: int,
    allow_truncated: bool = False,
    buffer_len: int | None = None,
) -> GGUFInfo:
    """Core pure-Python GGUF v2/v3 header parser shared by local files and byte buffers."""
    magic = _read_exact(fh, 4)
    if magic != GGUF_MAGIC:
        raise GGUFError(f"Invalid GGUF magic {magic!r} in {path} (expected b'GGUF')")

    (version,) = struct.unpack("<I", _read_exact(fh, 4))
    if version not in GGUF_SUPPORTED_VERSIONS:
        raise GGUFError(
            f"Unsupported GGUF version {version} in {path} "
            f"(supported: {GGUF_SUPPORTED_VERSIONS})"
        )

    tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fh, 16))
    metadata: dict[str, Any] = {}
    truncated = False

    for _ in range(kv_count):
        try:
            key = _read_gguf_string(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            # Skip tokenizer.* arrays immediately for speed.
            should_skip = key.startswith("tokenizer.") and vtype == _GGUF_TYPE_ARRAY
            value = _read_gguf_value(fh, vtype, skip=should_skip, buffer_len=buffer_len)
            if not should_skip:
                metadata[key] = value
        except _GGUFTruncatedEOF:
            if allow_truncated:
                truncated = True
                break
            raise

    arch = str(metadata.get("general.architecture", "unknown"))
    name = str(metadata.get("general.name", path.stem))

    def _get_int(*keys: str, default: int = 0) -> int:
        for k in keys:
            val = metadata.get(k)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
            if isinstance(val, list):
                non_zero = [v for v in val if isinstance(v, int) and not isinstance(v, bool) and v > 0]
                if non_zero:
                    return int(max(non_zero))
                ints = [v for v in val if isinstance(v, int) and not isinstance(v, bool)]
                if ints:
                    return int(ints[0])
        return default

    block_count = _get_int(f"{arch}.block_count", "llama.block_count", default=0)
    context_length = _get_int(f"{arch}.context_length", "llama.context_length", default=0)
    embedding_length = _get_int(f"{arch}.embedding_length", "llama.embedding_length", default=0)
    head_count = _get_int(
        f"{arch}.attention.head_count", "llama.attention.head_count", default=0
    )
    head_count_kv = _get_int(
        f"{arch}.attention.head_count_kv",
        "llama.attention.head_count_kv",
        default=head_count,
    )

    # Detect hybrid SSM/attention layer counts (e.g., Qwen3.5 / Nemotron-H / Jamba).
    attention_layers: int | None = None
    raw_kv_heads = metadata.get(f"{arch}.attention.head_count_kv")
    if isinstance(raw_kv_heads, list) and raw_kv_heads:
        active_attn = sum(
            1 for v in raw_kv_heads if isinstance(v, int) and not isinstance(v, bool) and v > 0
        )
        if 0 < active_attn < len(raw_kv_heads):
            attention_layers = active_attn
    if attention_layers is None and block_count > 0:
        full_attn_interval = _get_int(f"{arch}.full_attention_interval", default=0)
        if full_attn_interval > 1:
            attention_layers = max(1, block_count // full_attn_interval)

    default_key_len = (
        (embedding_length // head_count) if (embedding_length > 0 and head_count > 0) else 0
    )
    key_length = _get_int(
        f"{arch}.attention.key_length",
        "llama.attention.key_length",
        default=default_key_len,
    )
    value_length = _get_int(
        f"{arch}.attention.value_length",
        "llama.attention.value_length",
        default=key_length,
    )
    expert_count = _get_int(f"{arch}.expert_count", default=0)
    expert_used_count = _get_int(f"{arch}.expert_used_count", default=0)
    expert_shared_count = _get_int(f"{arch}.expert_shared_count", default=0)
    leading_dense_block_count = _get_int(f"{arch}.leading_dense_block_count", default=0)

    raw_ft = metadata.get("general.file_type")
    file_type = int(raw_ft) if isinstance(raw_ft, int) and not isinstance(raw_ft, bool) else None
    raw_qv = metadata.get("general.quantization_version")
    quant_ver = int(raw_qv) if isinstance(raw_qv, int) and not isinstance(raw_qv, bool) else None

    return GGUFInfo(
        path=path,
        file_size_bytes=file_size_bytes,
        file_size_gb=file_size_bytes / (1024.0**3),
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        architecture=arch,
        name=name,
        block_count=block_count,
        context_length=context_length,
        embedding_length=embedding_length,
        head_count=head_count,
        head_count_kv=head_count_kv,
        key_length=key_length,
        value_length=value_length,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        expert_shared_count=expert_shared_count,
        leading_dense_block_count=leading_dense_block_count,
        attention_layers=attention_layers,
        file_type=file_type,
        quantization_version=quant_ver,
        truncated=truncated,
        metadata=metadata,
    )


def parse_gguf_bytes(
    data: bytes,
    file_size_bytes: int,
    name: str = "model.gguf",
    *,
    allow_truncated: bool = True,
) -> GGUFInfo:
    """Parse a GGUF v2/v3 header from raw bytes (e.g. a 256KB-512KB HTTP Range prefix).

    Gracefully tolerates truncation after the GGUF header and initial KV metadata entries
    when `allow_truncated=True`, returning all architecture metadata parsed before EOF.
    """
    buf = io.BytesIO(data)
    return _parse_gguf_stream(
        buf,
        path=Path(name),
        file_size_bytes=file_size_bytes,
        allow_truncated=allow_truncated,
        buffer_len=len(data),
    )


def inspect_gguf(path: Path | str) -> GGUFInfo:
    """Parse a GGUF v2/v3 binary header in pure Python without external dependencies.

    Reads magic, version, tensor/KV counts, and architecture metadata (block_count,
    expert_count, expert_used_count, head_count_kv, embedding_length, context_length, etc.).
    Large tokenizer arrays are skipped via fast seeking so multi-GB files parse in milliseconds.
    """
    gguf_path = Path(path)
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")

    file_size_bytes = gguf_path.stat().st_size
    with gguf_path.open("rb") as fh:
        return _parse_gguf_stream(
            fh,
            path=gguf_path,
            file_size_bytes=file_size_bytes,
            allow_truncated=False,
        )


def build_llama_server_argv(plan: LaunchPlan, binary: str = "llama-server") -> list[str]:
    """Build the exact llama-server argv list for a computed LaunchPlan.

    Uses `-hf <repo>:<quant>` when `plan.hf_spec` is set, otherwise `-m <model_path>`.
    """
    argv: list[str] = [binary]
    if plan.hf_spec:
        argv.extend(["-hf", plan.hf_spec])
    else:
        argv.extend(["-m", plan.model_path])

    argv.extend(["-ngl", str(plan.n_gpu_layers)])

    if plan.use_override_tensor and plan.override_tensor_expr:
        argv.extend(["-ot", plan.override_tensor_expr])
    elif plan.is_moe and plan.n_cpu_moe > 0:
        argv.extend(["--n-cpu-moe", str(plan.n_cpu_moe)])

    argv.extend(["-c", str(plan.n_ctx)])

    if plan.flash_attn:
        argv.extend(
            [
                "-fa",
                "on",
                "-ctk",
                plan.kv_quant,
                "-ctv",
                plan.kv_quant,
            ]
        )

    argv.extend(
        [
            "-np",
            str(plan.n_parallel),
            "--cache-reuse",
            str(plan.cache_reuse),
        ]
    )

    if plan.jinja:
        argv.append("--jinja")

    argv.extend(
        [
            "--batch-size",
            str(plan.batch_size),
            "--ubatch-size",
            str(plan.ubatch_size),
            "-t",
            str(plan.threads),
            "--host",
            plan.host,
            "--port",
            str(plan.port),
        ]
    )

    if plan.metrics:
        argv.append("--metrics")
    if plan.slots:
        argv.append("--slots")

    return argv


def _ps_string_literal(arg: str) -> str:
    """Always emit a valid single-quoted PowerShell expression-mode string literal."""
    return "'" + arg.replace("'", "''") + "'"


def _ps_quote(arg: str) -> str:
    """Safely quote a single argument for PowerShell command-mode one-liners."""
    safe_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_./:\\")
    if arg and all(ch in safe_chars for ch in arg):
        return arg
    return _ps_string_literal(arg)


def render_bash_command(plan: LaunchPlan, binary: str = "llama-server") -> str:
    """Render a one-line Bash command for llama-server."""
    argv = build_llama_server_argv(plan, binary=binary)
    return " ".join(shlex.quote(tok) for tok in argv)


def render_powershell_command(plan: LaunchPlan, binary: str = "llama-server.exe") -> str:
    """Render a one-line PowerShell command for llama-server on Windows."""
    argv = build_llama_server_argv(plan, binary=binary)
    return " ".join(_ps_quote(tok) for tok in argv)


def render_bash_script(plan: LaunchPlan, binary: str = "llama-server") -> str:
    """Generate a standalone Linux/macOS Bash launch script (`start-llama-server.sh`)."""
    argv = build_llama_server_argv(plan, binary=binary)
    # Build flag list excluding binary, -m/-hf <model>, --host <host>, --port <port>
    extra_flags: list[str] = []
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok in ("-m", "-hf", "--host", "--port") and i + 1 < len(argv):
            i += 2
            continue
        extra_flags.append(shlex.quote(tok))
        i += 1

    moe_note = ""
    if plan.is_moe:
        if plan.use_override_tensor:
            moe_note = (
                f"# MoE offload: using -ot {OVERRIDE_ALL_EXPERTS_EXPR!r} (all routed experts in DDR5)\n"
            )
        else:
            moe_note = (
                f"# MoE offload: keeping {plan.gpu_moe_layers}/{plan.total_moe_layers} expert layers in VRAM, "
                f"{plan.n_cpu_moe} in DDR5 (--n-cpu-moe {plan.n_cpu_moe}).\n"
                f'# Tip: for 32k+ context or tight VRAM, replace --n-cpu-moe with: -ot "{OVERRIDE_ALL_EXPERTS_EXPR}"\n'
            )

    explanation_comments = "\n".join(f"# {line}" for line in plan.explanation.splitlines())
    flag_lines = " \\\n  ".join(extra_flags)

    if plan.hf_spec:
        source_notes = (
            "# Hugging Face (-hf) mode:\n"
            "#   llama-server downloads and caches the GGUF automatically from Hugging Face.\n"
            "#   For gated models, export HF_TOKEN=hf_... before running.\n"
            "#   For brand-new day-0 architectures, keep llama.cpp updated to the latest release.\n"
        )
        model_vars = (
            f'LLAMA_SERVER="${{LLAMA_SERVER:-{binary}}}"\n'
            f'HF_MODEL="${{1:-{plan.hf_spec}}}"\n'
            f'HOST="${{HOST:-{plan.host}}}"\n'
            f'PORT="${{PORT:-{plan.port}}}"\n'
            "\n"
        )
        model_flag_line = '  -hf "$HF_MODEL" \\\n'
    else:
        source_notes = ""
        model_vars = (
            f'LLAMA_SERVER="${{LLAMA_SERVER:-{binary}}}"\n'
            f'MODEL="${{1:-{plan.model_path}}}"\n'
            f'HOST="${{HOST:-{plan.host}}}"\n'
            f'PORT="${{PORT:-{plan.port}}}"\n'
            "\n"
            'if [[ ! -f "$MODEL" ]]; then\n'
            '  echo "Model file not found: $MODEL" >&2\n'
            '  echo "Usage: ./start-llama-server.sh /path/to/model.gguf" >&2\n'
            "  exit 1\n"
            "fi\n"
            "\n"
        )
        model_flag_line = '  -m "$MODEL" \\\n'

    return (
        "#!/usr/bin/env bash\n"
        "# Generated by Spitha Tuner — llama-server launcher (Linux)\n"
        f"# Model:    {plan.model_name}\n"
        f"# Hardware: {plan.hardware.gpu_name} ({plan.hardware.vram_gb:.0f}GB VRAM) + "
        f"{plan.hardware.ram_gb:.0f}GB RAM\n"
        f"# Estimate: ~{plan.estimated_vram_gb:.2f}GB VRAM ({plan.vram_headroom_gb:.2f}GB headroom) | "
        f"~{plan.estimated_kv_cache_gb:.2f}GB KV ({plan.kv_quant} @ {plan.n_ctx}) | "
        f"~{plan.estimated_ram_gb:.2f}GB RAM\n"
        f"{moe_note}"
        "#\n"
        f"{explanation_comments}\n"
        "#\n"
        f"{source_notes}"
        "# Networking / LAN / Tailscale:\n"
        "#   Default HOST=0.0.0.0 binds all interfaces (LAN + Tailscale).\n"
        "#   To restrict to localhost only:  HOST=127.0.0.1 ./start-llama-server.sh\n"
        "#   To bind only Tailscale IP:      HOST=100.x.y.z ./start-llama-server.sh\n"
        "set -euo pipefail\n"
        "\n"
        f"{model_vars}"
        'echo "Starting Spitha llama-server on http://${HOST}:${PORT} ..." \n'
        'exec "$LLAMA_SERVER" \\\n'
        f"{model_flag_line}"
        '  --host "$HOST" \\\n'
        '  --port "$PORT" \\\n'
        f"  {flag_lines}\n"
    )


def render_powershell_script(plan: LaunchPlan, binary: str = "llama-server.exe") -> str:
    """Generate a standalone Windows Gaming PC PowerShell launch script (`start-llama-server.ps1`)."""
    argv = build_llama_server_argv(plan, binary=binary)
    extra_args: list[str] = []
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok in ("-m", "-hf", "--host", "--port") and i + 1 < len(argv):
            i += 2
            continue
        extra_args.append(_ps_string_literal(tok))
        i += 1

    moe_note = ""
    if plan.is_moe:
        if plan.use_override_tensor:
            moe_note = (
                f"# MoE offload: using -ot '{OVERRIDE_ALL_EXPERTS_EXPR}' (all routed experts in DDR5)\n"
            )
        else:
            moe_note = (
                f"# MoE offload: keeping {plan.gpu_moe_layers}/{plan.total_moe_layers} expert layers in VRAM, "
                f"{plan.n_cpu_moe} in DDR5 (--n-cpu-moe {plan.n_cpu_moe}).\n"
                f"# Tip: for 32k+ context or tight VRAM, swap --n-cpu-moe for: '-ot', '{OVERRIDE_ALL_EXPERTS_EXPR}'\n"
            )

    explanation_comments = "\n".join(f"# {line}" for line in plan.explanation.splitlines())
    args_block = ",\n    ".join(extra_args)
    ps_host_default = _ps_string_literal(plan.host)
    ps_bin_default = _ps_string_literal(binary)

    if plan.hf_spec:
        ps_hf_default = _ps_string_literal(plan.hf_spec)
        source_notes = (
            "# Hugging Face (-hf) mode:\n"
            "#   llama-server downloads and caches the GGUF automatically from Hugging Face.\n"
            "#   For gated models, set $env:HF_TOKEN = 'hf_...' before running.\n"
            "#   For day-0 architectures, update llama.cpp: winget upgrade ggml.llamacpp\n"
        )
        param_block = (
            "param(\n"
            f"    [string]$HfModel = {ps_hf_default},\n"
            f"    [string]$HostAddr = {ps_host_default},\n"
            f"    [int]$Port = {plan.port},\n"
            f"    [string]$LlamaServer = {ps_bin_default}\n"
            ")\n"
        )
        validation_block = ""
        model_arg_line = "    '-hf', $HfModel,\n"
    else:
        ps_model_default = _ps_string_literal(plan.model_path)
        source_notes = ""
        param_block = (
            "param(\n"
            f"    [string]$Model = {ps_model_default},\n"
            f"    [string]$HostAddr = {ps_host_default},\n"
            f"    [int]$Port = {plan.port},\n"
            f"    [string]$LlamaServer = {ps_bin_default}\n"
            ")\n"
        )
        validation_block = (
            "if (-not (Test-Path -LiteralPath $Model)) {\n"
            '    Write-Error "Model file not found: $Model. Pass -Model C:\\path\\to\\model.gguf"\n'
            "    exit 1\n"
            "}\n"
            "\n"
        )
        model_arg_line = "    '-m', $Model,\n"

    return (
        "# Generated by Spitha Tuner — llama-server launcher (Windows PowerShell)\n"
        f"# Model:    {plan.model_name}\n"
        f"# Hardware: {plan.hardware.gpu_name} ({plan.hardware.vram_gb:.0f}GB VRAM) + "
        f"{plan.hardware.ram_gb:.0f}GB RAM\n"
        f"# Estimate: ~{plan.estimated_vram_gb:.2f}GB VRAM ({plan.vram_headroom_gb:.2f}GB headroom) | "
        f"~{plan.estimated_kv_cache_gb:.2f}GB KV ({plan.kv_quant} @ {plan.n_ctx}) | "
        f"~{plan.estimated_ram_gb:.2f}GB RAM\n"
        f"{moe_note}"
        "#\n"
        f"{explanation_comments}\n"
        "#\n"
        f"{source_notes}"
        "# Networking / LAN / Tailscale:\n"
        "#   Default -HostAddr 0.0.0.0 listens on LAN and Tailscale.\n"
        "#   Allow inbound port in Windows Firewall (Admin PowerShell) if connecting from another device:\n"
        f"#     New-NetFirewallRule -DisplayName 'Spitha llama-server' -Direction Inbound -Protocol TCP -LocalPort {plan.port} -Action Allow\n"
        "#   Or bind directly to your Tailscale IP: .\\start-llama-server.ps1 -HostAddr 100.x.y.z\n"
        "\n"
        f"{param_block}"
        "\n"
        "$ErrorActionPreference = 'Stop'\n"
        "\n"
        f"{validation_block}"
        "$ServerArgs = @(\n"
        f"{model_arg_line}"
        "    '--host', $HostAddr,\n"
        "    '--port', $Port.ToString(),\n"
        f"    {args_block}\n"
        ")\n"
        "\n"
        'Write-Host "Starting Spitha llama-server on http://${HostAddr}:${Port} ..." -ForegroundColor Cyan\n'
        "& $LlamaServer @ServerArgs\n"
    )


def write_launch_script(
    plan: LaunchPlan,
    kind: Literal["ps1", "sh"],
    output_path: Path | str | None = None,
    *,
    binary: str | None = None,
) -> Path:
    """Write a standalone `start-llama-server.ps1` or `start-llama-server.sh` script to disk."""
    norm_kind = kind.strip().lower().lstrip(".")
    if norm_kind == "ps1":
        dest = Path(output_path) if output_path is not None else Path("start-llama-server.ps1")
        content = render_powershell_script(plan, binary=binary or "llama-server.exe")
    elif norm_kind == "sh":
        dest = Path(output_path) if output_path is not None else Path("start-llama-server.sh")
        content = render_bash_script(plan, binary=binary or "llama-server")
    else:
        raise ValueError(f"Unsupported script kind {kind!r}. Expected 'ps1' or 'sh'.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8", newline="\n")

    if norm_kind == "sh" and os.name != "nt":
        try:
            current_mode = dest.stat().st_mode
            dest.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass

    return dest


__all__ = [
    "GGUFError",
    "GGUFInfo",
    "GGUF_MAGIC",
    "build_llama_server_argv",
    "inspect_gguf",
    "parse_gguf_bytes",
    "render_bash_command",
    "render_bash_script",
    "render_powershell_command",
    "render_powershell_script",
    "write_launch_script",
]
