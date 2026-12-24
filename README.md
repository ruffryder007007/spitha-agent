# Spitha (Σπίθα)

**A blazing-fast, KV-cache-first local AI agent harness** ("Spark" in Greek) engineered for **llama-server** and OpenAI-compatible local backends (LM Studio, Ollama) — built for **Linux, Windows, and macOS** on anything from an 8GB laptop or Apple Silicon Mac to a 12GB–24GB+ desktop workstation or remote LAN/Tailscale GPU host.

```
⚡ 48.2 tok/s | TTFT 180ms | KV hit 96.4% (3,420/3,548) | Ctx 22% (3.5k/16k) | Epoch 1
```

---

## Why Spitha Stays Fast

Most agent frameworks silently cripple local LLM inference by invalidating the KV cache on every single turn (injecting timestamps, shuffling tool schemas, rewriting system prompts with retrieved memories, or dropping messages from the front with sliding windows). When the KV prefix breaks, `llama-server` has to re-prefill thousands of tokens on every step — turning a snappy local model into a multi-second crawl.

Spitha is engineered around **llama.cpp KV-cache physics**:

```
┌────────────────────────────────────────────────────────────────────────────┐
│                       KV-CACHE IMMUTABLE PREFIX                            │
│  [1] Static System Prompt (byte-for-byte frozen — NO timestamps/mutation)  │
│  [2] Deterministic Compact Tool Schemas (~600 tok, sorted, 2 lazy MCP ops) │
│  [3] Frozen Epoch Preamble (pinned memories + last episode, set once/epoch)│
├────────────────────────────────────────────────────────────────────────────┤
│                       APPEND-ONLY EPOCH TURNS                              │
│  Turn 1 -> Tool Calls (SpillStore truncated) -> Turn 2 -> ... -> 75% ctx   │
│         ▲  95%+ KV cache hits (only new tokens prefilled!)  ▲              │
└────────────────────────────────────────────────────────────────────────────┘
                                  │
                     When ctx >= 75% (Epoch Compaction)
                                  ▼
      Summarize epoch -> persist episode to SQLite -> Start Epoch N+1
```

### Six Performance Pillars

1. **Prefix-Immutable KV Caching**: Pins every request to a dedicated server slot (`id_slot: 0`) with `cache_prompt: true`. The system prompt, optional lightweight `[agent]` identity, sorted tool schemas, and epoch preamble never mutate mid-epoch — achieving **90–99% KV cache hit rates** and sub-second warm TTFT.
2. **Discrete Epoch Compaction (No Sliding Windows)**: Sliding-window trimmers drop messages from the front of history, breaking the KV prefix on *every* turn. Spitha keeps history strictly append-only until ~75% of `n_ctx`, then performs one clean LLM-assisted epoch compaction and starts a fresh cached prefix.
3. **Hardware-Aware MoE & Dense Offloading**: `spitha scan` and `spitha launch` measure your GPU VRAM (NVIDIA, AMD, Apple Silicon unified memory, or CPU-only) and system RAM to calculate exact KV-cache budgets (`-fa on -ctk q8_0 -ctv q8_0`) and optimal MoE expert offload (`--n-cpu-moe` / `-ot ".ffn_.*_exps.=CPU"`).
4. **Spill-to-Disk Tool Truncation**: Oversized shell output, build logs, or web pages are automatically saved to disk (`SpillStore`). The model sees a compact head/tail preview and paginates exact line ranges via `read_spill(id, start_line, end_line)` without bloating context.
5. **Lazy MCP Schema Loading**: Instead of dumping 5,000–15,000 tokens of MCP tool definitions into every prompt, Spitha exposes just **2 tiny static meta-tools** (`mcp_list` and `mcp_call`) and connects to MCP servers lazily on demand.
6. **KV-Safe SQLite FTS5 Memory**: Zero external ML dependencies. Local SQLite (WAL + FTS5 BM25) builds a bounded, deterministic epoch preamble *only* at epoch boundaries, while the model recalls or stores facts mid-turn via `memory_search` / `memory_save` / `memory_forget`.

---

## Quickstart

### 1. Install Spitha

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (works identically on Linux, Windows, and macOS).

**One-line global install** (from [github.com/ruffryder007007/spitha-agent](https://github.com/ruffryder007007/spitha-agent)):

```bash
uv tool install git+https://github.com/ruffryder007007/spitha-agent.git
```

**Or clone and run from source:**

```bash
git clone https://github.com/ruffryder007007/spitha-agent.git
cd spitha-agent
uv sync
```

### 2. Scan Your PC & Run the 30-Second Setup Wizard

Inspect your CPU, RAM, and GPU/VRAM and immediately see which dense & MoE models fit your exact hardware:

```bash
spitha scan
```

Run the interactive 30-second onboarding wizard (auto-discovers local `llama-server`, LM Studio, or Ollama; supports remote LAN/Tailscale URLs; configures optional lightweight `[agent]` identity and theme):

```bash
spitha init

# Or non-interactive quick setup:
spitha init --yes --url http://127.0.0.1:8080 --name Atlas --user-name Alex --local
```

### 3. Launch a Tuned `llama-server` (or Connect to an Existing One)

`spitha launch` auto-detects your local hardware (or accepts explicit `--vram`, `--ram`, `--threads` when generating scripts for another machine) and writes ready-to-run PowerShell (`.ps1`) or Bash (`.sh`) scripts:

```bash
# Auto-detect local hardware and generate a tuned script for a built-in profile:
spitha launch qwen3-coder-30b-a3b --write-script sh    # Linux / macOS
spitha launch qwen3-coder-30b-a3b --write-script ps1   # Windows PowerShell

# Inspect any local .gguf file directly (pure-Python GGUF header reader):
spitha launch /path/to/model.gguf --write-script sh

# Plan for a different machine explicitly (e.g. a 12GB VRAM + 64GB RAM remote server):
spitha launch qwen3.6-35b-a3b --vram 12 --ram 64 --host 0.0.0.0 --port 8080 --write-script ps1
```

> **Key speed flags Spitha configures automatically:**
> - `-ngl 99` + optimal `--n-cpu-moe <N>` (or `-ngl 0` on CPU-only machines) — maximizes GPU residency while spilling excess sparse MoE experts cleanly to host RAM.
> - `-fa on -ctk q8_0 -ctv q8_0` — Flash Attention + quantized KV cache cuts KV VRAM roughly in half with near-lossless accuracy.
> - `-np 1 --cache-reuse 256 --jinja --slots --metrics` — dedicates 100% of context VRAM to your active agent slot with prefix reuse and live telemetry.

---

## What Models Can My PC Run?

Run **`spitha scan`** to get an exact, personalized breakdown for your machine (or `spitha profiles` to browse all built-in profiles). As a general guide:

| Hardware Tier | 100% VRAM (Blazing Fast) | Fast MoE Hybrid (VRAM + RAM) | Recommended Context |
| --- | --- | --- | --- |
| **8GB VRAM** (16–32GB RAM) | `gemma-4-e4b`, `qwen3-8b`, `qwen3.5-9b`, `glm-4-9b` | `gpt-oss-20b` (with 32GB+ RAM) | 8k–16k (`q8_0` / `q4_0` KV) |
| **12GB VRAM** (32–64GB RAM) | `qwen3-14b`, `qwen3.5-9b`, `glm-4-9b`, `qwen3-8b` | `gpt-oss-20b`, `qwen3-coder-30b-a3b`, `qwen3.6-35b-a3b`, `nemotron-30b-a3b` | 16k–32k (`q8_0` KV) |
| **16GB VRAM** (32–64GB RAM) | `gpt-oss-20b`, `qwen3-14b` | `qwen3-coder-30b-a3b`, `qwen3.6-35b-a3b` (mostly VRAM) | 16k–32k (`q8_0` KV) |
| **24GB+ VRAM** | `qwen3-coder-30b-a3b`, `qwen3.6-35b-a3b`, `gpt-oss-20b` | 70B+ MoE models via `spitha discover --moe` | 32k–64k+ (`q8_0` KV) |
| **Apple Silicon (16 / 32 / 64GB Unified)** | 16GB: `qwen3-8b` / `qwen3.5-9b` · 32GB: `qwen3-14b` / `gpt-oss-20b` · 64GB: `qwen3-coder-30b-a3b` / `qwen3.6-35b-a3b` | Unified Metal memory keeps attention & experts fast without PCIe hops | 16k–64k (`q8_0` KV) |
| **CPU-Only (32–64GB RAM)** | — | `gemma-4-e4b`, `qwen3-8b`, or 3B-active MoE (`gpt-oss-20b`, `qwen3-30b-a3b`) | 8k–16k |

---

## Running Newly Released Models (Day-0 Hugging Face Support)

You never have to wait for a built-in profile update to run a brand-new open-weight release. Spitha dynamically searches Hugging Face GGUF repositories and inspects the exact GGUF header over HTTP `Range` (reading only the first ~512KB — **zero model download required**) to pick the best quantization (never downgrading to 1–3 bit when a 4-bit quant fits VRAM + RAM) and emit ready-to-run `llama-server -hf ...` scripts:

```bash
# Discover trending or brand-new MoE GGUF models that fit your hardware
spitha discover --new --moe
spitha discover "qwen3.6" --trending --limit 10

# Zero-download inspection + VRAM/RAM plan + launcher script from any HF repo
spitha launch hf:unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF --write-script sh

# Pin an explicit quantization (including Unsloth Dynamic quants & multi-shard splits)
spitha launch hf:unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL --write-script ps1
```

> **Day-0 tip:** Brand-new architectures require a recent `llama.cpp` build (Windows: `winget upgrade ggml.llamacpp`, macOS: `brew upgrade llama.cpp`, Linux: latest GitHub release). Run `spitha doctor` to verify your running server's `build_info` and active model path.

---

## Connecting Locally or Over LAN / Tailscale

Point Spitha at localhost or any remote workstation on your LAN or Tailscale mesh:

```bash
# Option A: Environment variable
export SPITHA_URL="http://127.0.0.1:8080"       # or http://<HOST_IP>:8080 over LAN / Tailscale

# Option B: Interactive setup or config file
spitha init
spitha config show
```

Verify connectivity, latency, detected `n_ctx`, and slot count:

```bash
spitha doctor --url http://127.0.0.1:8080
```

Run a multi-turn KV-cache benchmark to measure cold prefill vs. warm KV-cached TTFT, cache hit %, and generation tok/s — with automatic tuning advice:

```bash
spitha bench --url http://127.0.0.1:8080 --turns 4
```

---

## Interactive TUI & One-Shot Mode

Launch the interactive TUI with **RGB-gradient `SPITHA` block-art banner**, live server connection card, **live rendered Markdown & syntax-highlighted code blocks**, animated spark spinners (`Igniting…` / `Thinking…` + `/think last`), tree-style tool badges, **pinned bottom status bar** (tok/s, KV hit %, visual context progress bar, epoch), dropdown slash-command autocomplete, multiline input (`Enter` sends, `Ctrl+J` or `Alt+Enter` inserts a newline), and **Omarchy auto-theming**:

```bash
spitha chat

# Pick a built-in theme (or leave default "auto" to follow Omarchy's current theme on Linux)
spitha chat --theme catppuccin   # auto | omarchy | tokyo-night | catppuccin | minimal | amber
```

One-shot non-interactive execution (great for scripts and pipelines):

```bash
spitha ask "Inspect pyproject.toml and summarize the project dependencies"

# Structured JSON output mode
spitha ask "List all Python files under src/" --json
```

### Interactive TUI Slash Commands

| Command | Action |
| --- | --- |
| `/help` | Show available slash commands |
| `/stats` | Detailed session telemetry (avg tok/s, avg TTFT, KV hit %, tokens saved, spill stats) |
| `/doctor` | Inspect live `llama-server` health, props, slots, build info & latency inside chat |
| `/copy` | Copy the last assistant response to the system clipboard (`wl-copy`/`xclip`/`xsel`/`pbcopy`/`clip`) |
| `/export [path]` | Export the conversation transcript & telemetry stats to a Markdown file |
| `/compact` | Manually trigger epoch compaction right now |
| `/memory [query]` | Search or list saved long-term SQLite memories |
| `/remember <fact>` | Save a pinned long-term memory immediately |
| `/mcp` | List configured MCP servers and lazy-loaded tools |
| `/think [last]` | Toggle live streaming of `<think>` / `reasoning_content` or inspect the previous turn's full reasoning (`/think last`) |
| `/theme [name]` | List available themes or switch themes live mid-session (`auto`, `omarchy`, `tokyo-night`, `catppuccin`, `minimal`, `amber`) |
| `/clear` | Start a fresh session epoch |
| `/quit` or `/exit` | Exit the TUI cleanly |

> **Omarchy Auto-Theming:** By default (`theme = "auto"` in `spitha.toml` or `SPITHA_THEME`), Spitha automatically reads `~/.config/omarchy/current/theme/colors.toml` on Linux to match your live desktop palette, falling back cleanly to `tokyo-night` on Windows, macOS, or non-Omarchy systems.

---

## Safe Self-Updating (`spitha update`)

Keep Spitha up to date without ever touching your config file or SQLite memory database:

```bash
# Check if a newer commit is available on GitHub without modifying anything
spitha update --check

# Upgrade safely (handles uv tool installs, git editable checkouts, and pip installs)
spitha update
```

- Your user config (`~/.config/spitha/config.toml` on Linux/macOS or `%APPDATA%\spitha\config.toml` on Windows) and persistent SQLite memory (`memory.db`) live outside the package environment and are **never modified or deleted** during updates.
- For editable git checkouts, `spitha update` refuses to pull over a dirty working tree unless you explicitly pass `--force`.

---

## Managing Persistent Memory from CLI

```bash
spitha memory add "Always prefer uv over pip in this repo" --category preference --pinned
spitha memory search "uv"
spitha memory list
spitha memory stats
spitha memory delete 1
```

---

## Configuration & Lazy MCP Servers

Run `spitha init` (or `spitha config init`) to generate a config file, or copy `spitha.example.toml`. Example configuration with lightweight KV-safe identity and lazy-loaded MCP servers (zero prompt bloat until invoked):

```toml
theme = "auto"
max_steps = 30

[server]
base_url = "http://127.0.0.1:8080"
model = "local"
slot_id = 0
cache_prompt = true
backend = "auto"

[context]
n_ctx = 16384
compact_threshold = 0.75
max_tool_output_chars = 8000
keep_recent_turns = 2
reserve_output_tokens = 2048

[memory]
enabled = true
max_preamble_chars = 1600

# Optional lightweight KV-safe agent identity (~40 tokens, frozen once in the static prefix — 0ms overhead):
[agent]
name = "Spitha"
user_name = ""
role = ""
style = "Concise, direct, and technical. Lead with answers and code."

[[mcp_servers]]
name = "filesystem-extra"
transport = "stdio"
command = ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/path/to/docs"]

[[mcp_servers]]
name = "internal-api"
transport = "http"
url = "http://127.0.0.1:9000/mcp"
```

Environment variables override config file defaults:
- `SPITHA_URL` — LLM server base URL
- `SPITHA_MODEL` — model name
- `SPITHA_CTX` — context window size (`n_ctx`)
- `SPITHA_API_KEY` — optional Bearer API key
- `SPITHA_THEME` — TUI theme override
- `SPITHA_MAX_STEPS` — max tool-use steps per turn (default `30`)
- `SPITHA_AGENT_NAME` / `SPITHA_USER_NAME` — lightweight identity overrides

---

## Development & Testing

```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check src tests
```

---

## License

MIT — see [LICENSE](LICENSE).
