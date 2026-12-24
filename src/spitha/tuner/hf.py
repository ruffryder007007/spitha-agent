"""Dynamic Hugging Face GGUF discovery and zero-download partial-header inspection."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import httpx

from spitha.tuner.hardware import (
    RTX_4070_SUPER_64GB,
    HardwareProfile,
    LaunchPlan,
    ModelProfile,
    plan_launch,
)
from spitha.tuner.launcher import GGUFError, GGUFInfo, parse_gguf_bytes

HF_API_BASE = "https://huggingface.co/api/models"
HF_WEB_BASE = "https://huggingface.co"

# Trusted day-0 GGUF quantizers and official model organizations.
TRUSTED_HF_ORGS: frozenset[str] = frozenset(
    {
        "unsloth",
        "bartowski",
        "ggml-org",
        "lmstudio-community",
        "qwen",
        "nvidia",
        "meta-llama",
        "google",
        "mistralai",
        "deepseek-ai",
        "zai-org",
        "openai",
        "thudm",
        "mradermacher",
        "bullerwins",
        "aesir-ai",
    }
)

# Preference order when a >=4-bit quality quant fits 100% in GPU VRAM.
# Never includes 1-bit/2-bit/3-bit quants so we never crush quality just to avoid DDR5 offload.
_VRAM_ONLY_QUANT_PREF: tuple[str, ...] = (
    "UD-Q6_K_XL",
    "Q6_K",
    "UD-Q5_K_XL",
    "UD-Q5_K_M",
    "Q5_K_M",
    "Q5_K_S",
    "UD-Q4_K_XL",
    "UD-Q4_K_M",
    "Q4_K_M",
    "MXFP4",
    "MXFP4_MOE",
    "UD-Q4_K_S",
    "Q4_K_S",
    "UD-IQ4_NL",
    "IQ4_NL",
    "UD-IQ4_XS",
    "IQ4_XS",
    "UD-Q8_K_XL",
    "Q8_0",
    "Q4_0",
)

_QUALITY_4BIT_OR_HIGHER_REGEX = re.compile(
    r"^(?:UD-)?(?:Q[4-8](?:_|$)|IQ4(?:_|$)|MXFP4(?:_|$)|BF16$|FP?16$|F32$)",
    re.IGNORECASE,
)

# Preference order when offloading MoE experts to 64GB DDR5 RAM (sweet-spot 4-bit so max
# expert layers stay in 12GB VRAM without sacrificing coding / tool-calling quality).
_HYBRID_MOE_QUANT_PREF: tuple[str, ...] = (
    "UD-Q4_K_XL",
    "UD-Q4_K_M",
    "Q4_K_M",
    "MXFP4",
    "MXFP4_MOE",
    "UD-IQ4_XS",
    "IQ4_XS",
    "UD-IQ4_NL",
    "IQ4_NL",
    "UD-Q4_K_S",
    "Q4_K_S",
    "Q4_0",
    "UD-Q4_K_L",
    "UD-Q3_K_XL",
    "UD-Q3_K_M",
    "Q3_K_M",
    "Q3_K_L",
    "Q3_K_S",
    "UD-IQ3_XXS",
    "IQ3_M",
    "IQ3_S",
    "IQ3_XS",
    "UD-Q5_K_XL",
    "UD-Q5_K_M",
    "Q5_K_M",
    "Q5_K_S",
    "UD-Q6_K_XL",
    "Q6_K",
    "UD-Q2_K_XL",
    "Q2_K",
    "IQ2_M",
    "IQ2_S",
    "IQ2_XS",
    "IQ2_XXS",
    "UD-Q8_K_XL",
    "Q8_0",
    "BF16",
    "F16",
)

# Subdirectory names that hold auxiliary / speculative / adapter GGUFs (never main LLM weights).
_AUXILIARY_DIRS: frozenset[str] = frozenset(
    {
        "mtp",
        "draft",
        "drafts",
        "speculative",
        "dflash",
        "eagle",
        "lora",
        "loras",
        "adapter",
        "adapters",
        "mmproj",
        "vision",
        "audio",
        "vocoder",
        "tokenizer",
        "imatrix",
    }
)

# Substrings in GGUF filenames identifying auxiliary / draft / projector / adapter weights.
_AUXILIARY_FILENAME_MARKERS: tuple[str, ...] = (
    "mmproj",
    "imatrix",
    "mtp-",
    "mtp_",
    "-mtp-",
    "-mtp.",
    "dflash-",
    "dflash_",
    "-dflash",
    "draft-",
    "draft_",
    "-draft",
    "eagle-",
    "eagle_",
    "-eagle",
    "lora",
    "adapter",
    "audio",
    "vision",
    "vocoder",
    "tokenizer",
)

_FULL_PRECISION_QUANTS: frozenset[str] = frozenset({"BF16", "F16", "FP16", "F32"})

# Regex matching standard llama.cpp, I-quant, MXFP4, and Unsloth Dynamic quantization tags.
_QUANT_REGEX = re.compile(
    r"(?:^|[-_./])("
    r"UD-(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_K_(?:XL|L|M|S)|Q[2-8]_K|Q[458]_[01])"
    r"|IQ[1-4]_(?:XXS|XS|S|M|NL)"
    r"|Q[2-8]_K_(?:XL|L|M|S)"
    r"|Q[2-8]_K"
    r"|Q[458]_[01]"
    r"|TQ[12]_0"
    r"|MXFP4(?:_MOE)?"
    r"|BF16|FP16|F16|F32"
    r")(?=$|[-_./])",
    re.IGNORECASE,
)

_SHARD_SUFFIX_REGEX = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_MOE_NAME_REGEX = re.compile(
    r"(?:\bA\d+(?:\.\d+)?B\b|[-_]A\d+(?:\.\d+)?B(?=$|[-_])|\bmoe\b|mixtral|deepseek[-_]?v[23]|"
    r"deepseek[-_]?r1|gpt[-_]?oss|llama[-_]?4|glm[-_]?4\.5|glm[-_]?4\.6|qwen3\.5[-_]?(?:35|30|122|397)b)",
    re.IGNORECASE,
)
_PARAMS_B_REGEX = re.compile(r"(?:^|[-_ /])(\d+(?:\.\d+)?)\s*B(?=$|[-_ /])", re.IGNORECASE)
_ACTIVE_B_REGEX = re.compile(r"(?:^|[-_ /])A(\d+(?:\.\d+)?)\s*B(?=$|[-_ /])", re.IGNORECASE)


@dataclass(slots=True)
class HFQuantOption:
    """A single quantization variant (single file or multi-shard group) inside an HF GGUF repo."""

    quant: str
    files: list[str]
    primary_file: str
    total_size_bytes: int
    total_size_gb: float
    shard_count: int
    fits_vram_only: bool = False
    fits_system: bool = True


@dataclass(slots=True)
class HFModelCandidate:
    """A Hugging Face GGUF repository returned by dynamic discovery search."""

    repo_id: str
    author: str
    downloads: int
    likes: int
    trending_score: float
    last_modified: str
    tags: list[str] = field(default_factory=list)
    is_moe: bool = False
    is_trusted_quantizer: bool = False
    gguf_architecture: str = ""
    gguf_total_params_b: float = 0.0
    estimated_size_gb: float = 0.0
    recommended_quant: str = "Q4_K_M"
    fit_summary: str = ""


@dataclass(slots=True)
class HFLaunchRecommendation:
    """Full day-0 Hugging Face inspection result and computed LaunchPlan."""

    repo_id: str
    selected_quant: str
    hf_spec: str
    selected_option: HFQuantOption
    available_quants: list[HFQuantOption]
    gguf_info: GGUFInfo | None
    metadata_source: Literal["gguf_range", "hf_api", "heuristic"]
    plan: LaunchPlan
    notes: list[str] = field(default_factory=list)


def is_hf_target(target: str) -> bool:
    """Return True if target looks like a Hugging Face spec (`hf:org/repo[:QUANT]` or `org/repo[:QUANT]`)."""
    raw = target.strip()
    if not raw:
        return False
    if raw.lower().startswith("hf:"):
        return True
    # Local files, relative paths, absolute paths, and Windows drive paths are NOT HF specs.
    if raw.startswith((".", "/", "~", "\\")) or (len(raw) >= 2 and raw[1] == ":"):
        return False
    if "\\" in raw:
        return False
    if Path(raw).exists():
        return False
    # Exactly one slash (`org/repo` or `org/repo:QUANT`) and does not end with `.gguf`
    base = raw.split(":", 1)[0]
    parts = base.split("/")
    return len(parts) == 2 and all(bool(p) for p in parts) and not base.lower().endswith(".gguf")


def parse_hf_target(target: str) -> tuple[str, str | None]:
    """Parse `hf:org/repo:QUANT`, `hf:org/repo`, `org/repo:QUANT`, or `org/repo`."""
    raw = target.strip()
    if raw.lower().startswith("hf:"):
        raw = raw[3:].strip()
    if not raw:
        raise ValueError("Empty Hugging Face repository specification.")

    if ":" in raw:
        repo_part, quant_part = raw.split(":", 1)
        repo_id = repo_part.strip().strip("/")
        quant = quant_part.strip() or None
    else:
        repo_id = raw.strip().strip("/")
        quant = None

    parts = repo_id.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(
            f"Invalid Hugging Face repo_id {target!r}. Expected 'org/repo' or 'hf:org/repo:QUANT'."
        )
    return repo_id, quant


def _hf_headers(hf_token: str = "") -> dict[str, str]:
    token = hf_token or os.environ.get("HF_TOKEN", "").strip()
    headers = {"User-Agent": "spitha-tuner/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _is_auxiliary_gguf_path(rfilename: str) -> bool:
    """Return True if a GGUF path is an auxiliary/draft/MTP/projector/adapter file."""
    normalized = rfilename.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    if not parts:
        return True
    dir_parts = parts[:-1]
    base_lower = parts[-1].lower()

    if any(d.lower() in _AUXILIARY_DIRS for d in dir_parts):
        return True
    return any(marker in base_lower for marker in _AUXILIARY_FILENAME_MARKERS)


def _extract_quant_from_filename(rfilename: str) -> str | None:
    """Extract normalized quantization name from a GGUF filename or subdirectory."""
    normalized = rfilename.replace("\\", "/")
    if not normalized.lower().endswith(".gguf"):
        return None
    if _is_auxiliary_gguf_path(normalized):
        return None

    parts = [p for p in normalized.split("/") if p]
    base_name = parts[-1]

    # For folder-structured repos (e.g. Unsloth `UD-Q4_K_XL/...-00001-of-00002.gguf`,
    # `UD-IQ4_XS/...`, `UD-Q4_K_M/...`), prefer the exact quant folder tag that `llama-server -hf`
    # matches against.
    if len(parts) > 1:
        parent_dir = parts[-2]
        parent_match = _QUANT_REGEX.fullmatch(parent_dir)
        if parent_match:
            return parent_match.group(1).upper()

    stem = base_name[:-5]  # strip .gguf
    stem_no_shard = _SHARD_SUFFIX_REGEX.sub("", stem)

    match = _QUANT_REGEX.search(stem_no_shard)
    if match:
        return match.group(1).upper()

    # Fallback: check any ancestor folder name for a quant tag.
    if len(parts) > 1:
        parent_path = "/".join(parts[:-1])
        pmatch = _QUANT_REGEX.search(parent_path)
        if pmatch:
            return pmatch.group(1).upper()

    return "DEFAULT"


def _extract_sibling_size(sibling: dict[str, Any]) -> int:
    """Read byte size from an HF API sibling entry (supports `size` and `lfs.size`)."""
    size = sibling.get("size")
    if isinstance(size, int) and size > 0:
        return size
    lfs = sibling.get("lfs")
    if isinstance(lfs, dict):
        lfs_size = lfs.get("size")
        if isinstance(lfs_size, int) and lfs_size > 0:
            return lfs_size
    return 0


def _filter_tiny_auxiliary_outliers(options: list[HFQuantOption]) -> list[HFQuantOption]:
    """Exclude tiny (<15% of main model) stray auxiliary GGUFs when real >10GB quants exist.

    Even if an unfamiliar speculative/draft/auxiliary filename slips past name filters,
    no real quantized copy of the same model is <15% the size of its standard/Q8 quant
    (even IQ1_S at ~1.7 bpw is ~20% of Q8_0 at ~8.5 bpw).
    """
    non_fp_sized = [
        o
        for o in options
        if o.total_size_gb > 0.0 and o.quant.upper() not in _FULL_PRECISION_QUANTS
    ]
    if len(non_fp_sized) < 2:
        return options

    ref_gb = max(o.total_size_gb for o in non_fp_sized)
    if ref_gb < 10.0:
        return options

    min_plausible_gb = ref_gb * 0.15
    plausible = [
        o for o in options if o.total_size_gb == 0.0 or o.total_size_gb >= min_plausible_gb
    ]
    return plausible or options


def parse_hf_quants(
    siblings: list[dict[str, Any]],
    hardware: HardwareProfile = RTX_4070_SUPER_64GB,
) -> list[HFQuantOption]:
    """Group GGUF files (including multi-shard splits) into sorted HFQuantOption entries."""
    grouped: dict[str, list[tuple[str, int]]] = {}
    for entry in siblings:
        if not isinstance(entry, dict):
            continue
        rfilename = str(entry.get("rfilename") or "")
        quant = _extract_quant_from_filename(rfilename)
        if not quant:
            continue
        size_bytes = _extract_sibling_size(entry)
        grouped.setdefault(quant, []).append((rfilename, size_bytes))

    usable_vram_gb = max(1.0, hardware.vram_gb - 2.2)
    usable_system_gb = hardware.vram_gb + hardware.ram_gb * 0.85

    options: list[HFQuantOption] = []
    for quant, file_entries in grouped.items():
        # Sort so shard 00001-of-NNNNN is always first (contains the GGUF metadata header).
        file_entries.sort(key=lambda item: item[0])
        files = [f for f, _ in file_entries]
        total_bytes = sum(sz for _, sz in file_entries)
        total_gb = round(total_bytes / (1024.0**3), 2) if total_bytes > 0 else 0.0
        options.append(
            HFQuantOption(
                quant=quant,
                files=files,
                primary_file=files[0],
                total_size_bytes=total_bytes,
                total_size_gb=total_gb,
                shard_count=len(files),
                fits_vram_only=(0.0 < total_gb <= usable_vram_gb),
                fits_system=(total_gb == 0.0 or total_gb <= usable_system_gb),
            )
        )

    options.sort(key=lambda opt: (opt.total_size_bytes == 0, opt.total_size_bytes, opt.quant))

    # Do not mark tiny stray auxiliary outliers (<15% of main >10GB model) as "100% VRAM fit".
    plausible_ids = {id(o) for o in _filter_tiny_auxiliary_outliers(options)}
    for opt in options:
        if id(opt) not in plausible_ids:
            opt.fits_vram_only = False

    return options


def _is_quality_4bit_or_higher(quant: str) -> bool:
    """Return True for >=4-bit quality quants (never 1-bit/2-bit/3-bit like TQ1/IQ1/IQ2/Q2/IQ3/Q3)."""
    return bool(_QUALITY_4BIT_OR_HIGHER_REGEX.match(quant.strip()))


def select_best_quant(
    options: list[HFQuantOption],
    hardware: HardwareProfile = RTX_4070_SUPER_64GB,
    requested_quant: str | None = None,
) -> HFQuantOption:
    """Pick the requested quant or auto-select the best quant for `hardware`."""
    if not options:
        raise ValueError("No GGUF model files found in repository.")

    if requested_quant:
        req_norm = requested_quant.strip().upper()
        for opt in options:
            if opt.quant.upper() == req_norm:
                return opt
        for opt in options:
            if req_norm in opt.quant.upper():
                return opt
        avail = ", ".join(o.quant for o in options)
        raise ValueError(
            f"Quantization {requested_quant!r} not found in repo. Available quants: {avail}"
        )

    # Guard against stray tiny auxiliary GGUFs (<15% of main >10GB model) masquerading as main quants.
    candidates = _filter_tiny_auxiliary_outliers(options)

    # Filter to options that fit comfortably in VRAM + DDR5 RAM.
    fitting_system = [o for o in candidates if o.fits_system]
    pool = fitting_system or candidates

    # 1. Only prioritize 100% VRAM fit for >=4-bit quality quants (Q4/IQ4/MXFP4/Q5/Q6/Q8).
    #    Never downgrade to 1-bit/2-bit/3-bit (TQ1/IQ1/IQ2/Q2/IQ3/Q3) just to squeeze into VRAM
    #    when a high-quality 4-bit quant fits comfortably in VRAM + DDR5 RAM!
    vram_only_quality = [
        o for o in pool if o.fits_vram_only and _is_quality_4bit_or_higher(o.quant)
    ]
    if vram_only_quality:
        vram_by_quant = {o.quant.upper(): o for o in vram_only_quality}
        for pref in _VRAM_ONLY_QUANT_PREF:
            if pref in vram_by_quant:
                return vram_by_quant[pref]
        return max(vram_only_quality, key=lambda o: o.total_size_bytes)

    # 2. Otherwise (e.g. 20B-80B MoE on 12GB VRAM + 64GB DDR5), prefer sweet-spot 4-bit quants.
    pool_by_quant = {o.quant.upper(): o for o in pool}
    for pref in _HYBRID_MOE_QUANT_PREF:
        if pref in pool_by_quant:
            return pool_by_quant[pref]

    # 3. Fallback: pick the median/smallest fitting option.
    return pool[0]


def _detect_moe_from_metadata(
    repo_id: str,
    tags: list[str],
    gguf_meta: dict[str, Any] | None,
) -> bool:
    if isinstance(gguf_meta, dict):
        arch = str(gguf_meta.get("architecture") or "").lower()
        if "moe" in arch or "mixtral" in arch or "deepseek" in arch:
            return True
        expert_count = gguf_meta.get("expert_count")
        if isinstance(expert_count, int) and expert_count > 0:
            return True
    if any(t.lower() in ("moe", "mixture-of-experts") for t in tags):
        return True
    return bool(_MOE_NAME_REGEX.search(repo_id))


def _estimate_fit_summary(
    *,
    is_moe: bool,
    est_size_gb: float,
    total_params_b: float,
    hardware: HardwareProfile,
) -> str:
    size_gb = est_size_gb
    if size_gb <= 0.0 and total_params_b > 0.0:
        size_gb = round(total_params_b * 0.58, 1)

    if size_gb <= 0.0:
        return "MoE (inspect)" if is_moe else "Inspect for fit"

    usable_vram = max(1.0, hardware.vram_gb - 2.2)
    usable_system = hardware.vram_gb + hardware.ram_gb * 0.85

    if size_gb <= usable_vram:
        return f"100% VRAM (~{size_gb:.1f}GB)"
    if size_gb <= usable_system:
        if is_moe:
            return f"MoE VRAM+RAM (~{size_gb:.1f}GB)"
        return f"Partial CPU split (~{size_gb:.1f}GB)"
    return f"Exceeds RAM (~{size_gb:.1f}GB)"


def _infer_params_b_from_name(repo_id: str) -> tuple[float, float]:
    """Infer (total_params_b, active_params_b) heuristically from a repo name."""
    total_b = 0.0
    active_b = 0.0
    m_active = _ACTIVE_B_REGEX.search(repo_id)
    if m_active:
        active_b = float(m_active.group(1))
    matches = [float(m.group(1)) for m in _PARAMS_B_REGEX.finditer(repo_id)]
    if matches:
        total_b = max(matches)
    if total_b > 0.0 and active_b == 0.0:
        active_b = total_b
    return total_b, active_b


async def search_hf_gguf(
    query: str = "",
    *,
    sort: Literal["trending", "lastModified", "downloads", "new"] = "trending",
    limit: int = 12,
    moe_only: bool = False,
    hardware: HardwareProfile = RTX_4070_SUPER_64GB,
    client: httpx.AsyncClient | None = None,
    hf_token: str = "",
    timeout_s: float = 20.0,
) -> list[HFModelCandidate]:
    """Search Hugging Face for brand-new, trending, or popular open-weight GGUF repos."""
    if limit <= 0:
        return []

    sort_map = {
        "trending": "trendingScore",
        "lastmodified": "lastModified",
        "new": "lastModified",
        "recent": "lastModified",
        "downloads": "downloads",
        "likes": "likes",
    }
    api_sort = sort_map.get(sort.strip().lower(), "trendingScore")
    fetch_limit = min(100, max(limit * 3, 30))

    params: dict[str, str] = {
        "filter": "gguf",
        "sort": api_sort,
        "direction": "-1",
        "limit": str(fetch_limit),
    }
    if query.strip():
        params["search"] = query.strip()

    headers = _hf_headers(hf_token)
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s, follow_redirects=True)

    try:
        resp = await http.get(HF_API_BASE, params=params, headers=headers)
        resp.raise_for_status()
        payload = resp.json()
    finally:
        if owns_client:
            await http.aclose()

    if not isinstance(payload, list):
        return []

    candidates: list[HFModelCandidate] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        repo_id = str(item.get("id") or item.get("modelId") or "").strip()
        if not repo_id or "/" not in repo_id:
            continue

        author = repo_id.split("/", 1)[0]
        tags = [str(t) for t in (item.get("tags") or []) if isinstance(t, str)]
        gguf_meta = item.get("gguf") if isinstance(item.get("gguf"), dict) else {}
        is_moe = _detect_moe_from_metadata(repo_id, tags, gguf_meta)
        if moe_only and not is_moe:
            continue

        is_trusted = author.lower() in TRUSTED_HF_ORGS
        arch = str(gguf_meta.get("architecture") or "")
        raw_total = gguf_meta.get("total")
        total_b = round(float(raw_total) / 1e9, 1) if isinstance(raw_total, (int, float)) and raw_total > 0 else 0.0
        if total_b <= 0.0:
            total_b, _ = _infer_params_b_from_name(repo_id)

        siblings = item.get("siblings") if isinstance(item.get("siblings"), list) else []
        rec_quant = "UD-Q4_K_XL" if author.lower() == "unsloth" else "Q4_K_M"
        est_size_gb = round(total_b * 0.58, 1) if total_b > 0.0 else 0.0
        if siblings:
            q_opts = parse_hf_quants(siblings, hardware=hardware)
            if q_opts:
                best = select_best_quant(q_opts, hardware=hardware)
                rec_quant = best.quant
                if best.total_size_gb > 0.0:
                    est_size_gb = best.total_size_gb

        fit_summary = _estimate_fit_summary(
            is_moe=is_moe,
            est_size_gb=est_size_gb,
            total_params_b=total_b,
            hardware=hardware,
        )

        candidates.append(
            HFModelCandidate(
                repo_id=repo_id,
                author=author,
                downloads=int(item.get("downloads", 0) or 0),
                likes=int(item.get("likes", 0) or 0),
                trending_score=float(item.get("trendingScore", 0.0) or 0.0),
                last_modified=str(item.get("lastModified") or ""),
                tags=tags,
                is_moe=is_moe,
                is_trusted_quantizer=is_trusted,
                gguf_architecture=arch,
                gguf_total_params_b=total_b,
                estimated_size_gb=est_size_gb,
                recommended_quant=rec_quant,
                fit_summary=fit_summary,
            )
        )

    # Gently prefer trusted day-0 quantizers (unsloth, bartowski, ggml-org, etc.) on trending/search
    # while preserving pure recency order when sorting by lastModified/new.
    if api_sort != "lastModified":
        candidates.sort(
            key=lambda c: (
                1 if c.is_trusted_quantizer else 0,
                c.trending_score if api_sort == "trendingScore" else float(c.downloads),
                c.likes,
            ),
            reverse=True,
        )

    return candidates[:limit]


def _profile_from_hf_fallback(
    *,
    repo_id: str,
    selected: HFQuantOption,
    gguf_meta: dict[str, Any] | None,
    tags: list[str],
) -> tuple[ModelProfile, Literal["hf_api", "heuristic"]]:
    """Build a ModelProfile from HF API `gguf` card metadata or filename/size heuristics."""
    meta = gguf_meta if isinstance(gguf_meta, dict) else {}
    has_hf_gguf = bool(meta.get("architecture") or meta.get("context_length") or meta.get("total"))
    source: Literal["hf_api", "heuristic"] = "hf_api" if has_hf_gguf else "heuristic"

    arch = str(meta.get("architecture") or "unknown")
    is_moe = _detect_moe_from_metadata(repo_id, tags, meta)

    raw_total = meta.get("total")
    inferred_total_b, inferred_active_b = _infer_params_b_from_name(repo_id)
    if isinstance(raw_total, (int, float)) and raw_total > 0:
        total_b = round(float(raw_total) / 1e9, 1)
    elif inferred_total_b > 0:
        total_b = inferred_total_b
    else:
        total_b = round(max(1.0, selected.total_size_gb / 0.58), 1)

    size_gb = selected.total_size_gb if selected.total_size_gb > 0.0 else round(total_b * 0.58, 2)
    ctx_len = int(meta.get("context_length", 0) or 0) or 32768

    # Reasonable layer & KV-head defaults scaled by model size when Range header was unavailable.
    if total_b >= 60:
        layers, kv_heads, head_dim = 64, 4, 128
    elif total_b >= 25:
        layers, kv_heads, head_dim = 48, 4, 128
    elif total_b >= 12:
        layers, kv_heads, head_dim = 40, 8, 128
    else:
        layers, kv_heads, head_dim = 32, 8, 128

    if is_moe:
        non_expert_gb = round(size_gb * 0.15, 3)
        expert_total_gb = round(max(0.0, size_gb - non_expert_gb), 3)
        moe_layers = layers
        active_b = inferred_active_b if 0 < inferred_active_b < total_b else round(max(2.0, total_b * 0.12), 1)
        num_experts = int(meta.get("expert_count", 0) or 64)
        num_active = int(meta.get("expert_used_count", 0) or 8)
    else:
        non_expert_gb = round(size_gb, 3)
        expert_total_gb = 0.0
        moe_layers = 0
        active_b = total_b
        num_experts = 0
        num_active = 0

    display_name = repo_id.split("/", 1)[-1]
    profile = ModelProfile(
        key=display_name.lower(),
        display_name=f"{display_name} ({selected.quant})",
        architecture=arch,
        is_moe=is_moe,
        total_params_b=total_b,
        active_params_b=active_b,
        num_layers=layers,
        num_experts=num_experts,
        num_active_experts=num_active,
        kv_heads=kv_heads,
        head_dim=head_dim,
        default_quant=selected.quant,
        file_size_gb=round(size_gb, 3),
        non_expert_gb=non_expert_gb,
        expert_total_gb=expert_total_gb,
        moe_layers=moe_layers,
        hf_repo=repo_id,
        default_filename=selected.primary_file,
        recommended_ctx=min(32768, ctx_len),
        notes=f"Estimated from Hugging Face {source} metadata for {repo_id}.",
    )
    return profile, source


async def inspect_hf_repo(
    repo_id: str,
    *,
    quant: str | None = None,
    hardware: HardwareProfile = RTX_4070_SUPER_64GB,
    n_ctx: int = 16384,
    kv_quant: str = "q8_0",
    host: str = "0.0.0.0",
    port: int = 8080,
    override_all_experts: bool = False,
    range_bytes: int = 524288,
    client: httpx.AsyncClient | None = None,
    hf_token: str = "",
    timeout_s: float = 25.0,
) -> HFLaunchRecommendation:
    """Inspect any Hugging Face GGUF repository without downloading the model.

    1. Fetches `/api/models/<repo_id>?blobs=true` for exact file sizes and `gguf` card metadata.
    2. Groups single-file and multi-shard quantizations (including Unsloth Dynamic `UD-*` quants)
       and selects the best fit for `hardware` (or honors explicit `quant`).
    3. Fetches ONLY the first `range_bytes` (default 512KB) of the primary `.gguf` shard via
       HTTP `Range` to extract exact architecture, layer count, MoE expert count, and KV heads
       with `parse_gguf_bytes` (falling back gracefully to HF API / size heuristics if blocked).
    4. Returns a complete `LaunchPlan` configured for `llama-server -hf <repo_id>:<quant>`.
    """
    parsed_repo, inline_quant = parse_hf_target(repo_id)
    effective_quant = quant or inline_quant

    headers = _hf_headers(hf_token)
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s, follow_redirects=True)
    notes: list[str] = []

    try:
        api_url = f"{HF_API_BASE}/{parsed_repo}"
        resp = await http.get(api_url, params={"blobs": "true"}, headers=headers)
        resp.raise_for_status()
        model_data = resp.json()
        if not isinstance(model_data, dict):
            raise ValueError(f"Unexpected Hugging Face API response for {parsed_repo}")

        siblings = model_data.get("siblings") or []
        tags = [str(t) for t in (model_data.get("tags") or []) if isinstance(t, str)]
        gguf_card_meta = model_data.get("gguf") if isinstance(model_data.get("gguf"), dict) else {}

        available_quants = parse_hf_quants(siblings, hardware=hardware)
        if not available_quants:
            raise ValueError(
                f"No GGUF files found in Hugging Face repo '{parsed_repo}'. "
                "Try an official or community GGUF repo (e.g. unsloth/*-GGUF or bartowski/*-GGUF)."
            )

        selected = select_best_quant(
            available_quants, hardware=hardware, requested_quant=effective_quant
        )

        # Fetch only the first 256KB-512KB of the primary shard to parse exact GGUF KV metadata.
        gguf_info: GGUFInfo | None = None
        metadata_source: Literal["gguf_range", "hf_api", "heuristic"] = "heuristic"
        profile: ModelProfile | None = None

        encoded_file = quote(selected.primary_file, safe="/")
        resolve_url = f"{HF_WEB_BASE}/{parsed_repo}/resolve/main/{encoded_file}"
        range_headers = {**headers, "Range": f"bytes=0-{max(4096, range_bytes) - 1}"}

        try:
            r_resp = await http.get(resolve_url, headers=range_headers, follow_redirects=True)
            if r_resp.status_code in (200, 206) and r_resp.content.startswith(b"GGUF"):
                total_bytes = selected.total_size_bytes
                if total_bytes <= 0:
                    # Try parsing total size from Content-Range: bytes 0-524287/18500000000
                    cr = r_resp.headers.get("content-range", "")
                    if "/" in cr:
                        try:
                            total_bytes = int(cr.rsplit("/", 1)[-1])
                        except ValueError:
                            total_bytes = len(r_resp.content)
                    else:
                        total_bytes = len(r_resp.content)
                    selected.total_size_bytes = total_bytes
                    selected.total_size_gb = round(total_bytes / (1024.0**3), 2)

                parsed_info = parse_gguf_bytes(
                    r_resp.content,
                    file_size_bytes=total_bytes,
                    name=selected.primary_file,
                    allow_truncated=True,
                )
                if parsed_info.block_count > 0:
                    gguf_info = parsed_info
                    profile = parsed_info.to_model_profile(quant_override=selected.quant)
                    metadata_source = "gguf_range"
                else:
                    notes.append(
                        "Partial GGUF header did not include architecture block_count within "
                        f"first {range_bytes // 1024}KB; using Hugging Face API metadata."
                    )
            else:
                notes.append(
                    f"HTTP Range GGUF header probe returned status {r_resp.status_code}; "
                    "falling back to Hugging Face API metadata."
                )
        except (httpx.HTTPError, GGUFError) as exc:
            notes.append(f"Range header inspection unavailable ({exc}); using fallback metadata.")

        if profile is None:
            profile, metadata_source = _profile_from_hf_fallback(
                repo_id=parsed_repo,
                selected=selected,
                gguf_meta=gguf_card_meta,
                tags=tags,
            )
    finally:
        if owns_client:
            await http.aclose()

    hf_spec = (
        f"{parsed_repo}:{selected.quant}"
        if selected.quant and selected.quant != "DEFAULT"
        else parsed_repo
    )

    plan = plan_launch(
        profile,
        hardware=hardware,
        n_ctx=n_ctx,
        kv_quant=kv_quant,
        host=host,
        port=port,
        override_all_experts=override_all_experts,
        model_path=selected.primary_file,
        hf_spec=hf_spec,
    )

    if selected.shard_count > 1:
        notes.append(
            f"Multi-shard quantization ({selected.shard_count} shards, "
            f"{selected.total_size_gb:.2f} GB total) — llama-server -hf downloads all shards automatically."
        )
    notes.append(
        "Day-0 models may require the latest llama.cpp build "
        "(Windows: `winget upgrade ggml.llamacpp` / GitHub releases)."
    )

    return HFLaunchRecommendation(
        repo_id=parsed_repo,
        selected_quant=selected.quant,
        hf_spec=hf_spec,
        selected_option=selected,
        available_quants=available_quants,
        gguf_info=gguf_info,
        metadata_source=metadata_source,
        plan=plan,
        notes=notes,
    )


__all__ = [
    "HF_API_BASE",
    "HF_WEB_BASE",
    "HFLaunchRecommendation",
    "HFModelCandidate",
    "HFQuantOption",
    "TRUSTED_HF_ORGS",
    "inspect_hf_repo",
    "is_hf_target",
    "parse_hf_quants",
    "parse_hf_target",
    "search_hf_gguf",
    "select_best_quant",
]
