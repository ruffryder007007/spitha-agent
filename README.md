# Spitha (Σπίθα)

**A blazing-fast, KV-cache-first local AI agent harness** ("Spark" in Greek) engineered specifically for running **30B MoE models on consumer GPUs** (like an **NVIDIA RTX 4070 SUPER 12GB VRAM + 64GB DDR5 RAM** Gaming PC) over localhost, LAN, or Tailscale — natively cross-platform on **Linux** and **Windows**.

```
⚡ 48.2 tok/s | TTFT 180ms | KV hit 96.4% (3,420/3,548) | Ctx 22% (3.5k/16k) | Epoch 1
```

---

## Why Spitha Stays Fast

Most general-purpose agent frameworks silently cripple local `llama-server` performance by invalidating the KV cache on every single turn (injecting timestamps, shuffling tool schemas, rewriting system prompts with retrieved memories, or dropping messages from the front with sliding windows). When the KV prefix breaks, `llama-server` has to re-prefill thousands of tokens on every step — turning a snappy local model into a multi-second crawl.

Spitha is built from the ground up around **llama.cpp KV-cache physics**:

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

1. **Prefix-Immutable KV Caching**: Pins every request to a dedicated server slot (`id_slot: 0`) with `cache_prompt: true`. The system prompt, sorted tool schemas, and epoch preamble never mutate mid-epoch — achieving **90–99% KV cache hit rates** and sub-second warm TTFT.
2. **Discrete Epoch Compaction (No Sliding Windows)**: Sliding-window trimmers drop messages from the front of history, breaking the KV prefix on *every* turn. Spitha keeps history strictly append-only until ~75% of `n_ctx`, then performs one clean LLM-assisted epoch compaction and starts a fresh cached prefix.
3. **Selective MoE CPU Expert Offloading**: On a 12GB RTX 4070 SUPER + 64GB DDR5 Gaming PC, dense attention layers, shared experts, and quantized KV cache (`q8_0` + Flash Attention) stay hot in 12GB VRAM while `--n-cpu-moe` spills only the excess routed MoE experts to fast DDR5 RAM.
4. **Spill-to-Disk Tool Truncation**: Oversized shell output, build logs, or web pages are automatically saved to disk (`SpillStore`). The model sees a compact head/tail preview and can paginate exact line ranges via `read_spill(id, start_line, end_line)` without bloating context.
5. **Lazy MCP Schema Loading**: Instead of dumping 5,000–15,000 tokens of MCP tool definitions into every prompt, Spitha exposes just **2 tiny static meta-tools** (`mcp_list` and `mcp_call`) and connects to MCP servers lazily on demand.
6. **KV-Safe SQLite FTS5 Memory**: Zero external ML dependencies. Local SQLite (WAL + FTS5 BM25) builds a bounded, deterministic epoch preamble *only* at epoch boundaries, while the model recalls or stores facts mid-turn via `memory_search` / `memory_save` / `memory_forget`.

---

## Recommended Models for RTX 4070 SUPER (12GB VRAM) + 64GB DDR5

Run `spitha profiles` to inspect all built-in profiles and live VRAM/RAM budgets.

| Profile | Model | Type | Active / Total | Rec. Quant | Best For |
| --- | --- | --- | --- | --- | --- |
| `qwen3-coder-30b-a3b` | Qwen3-Coder-30B-A3B | MoE | ~3B / 30B | `Q4_K_M` / `IQ4_XS` | Coding agent, tool use, fast MoE |
| `qwen3-30b-a3b` | Qwen3-30B-A3B | MoE | ~3B / 30B | `Q4_K_M` / `IQ4_XS` | General reasoning + tool calling |
| `gpt-oss-20b` | GPT-OSS-20B | MoE | ~3.6B / 20B | `MXFP4` / `Q4_K_M` | Ultra-fast near-VRAM-fit MoE |
| `nemotron-30b-a3b` | Nemotron-30B-A3B | MoE | ~3B / 30B | `Q4_K_M` / `IQ4_XS` | Long-context reasoning & synthesis |
| `qwen3-14b` | Qwen3-14B | Dense | 14B / 14B | `Q4_K_M` | High quality, 100% VRAM fit |
| `glm-4-9b` | GLM-4-9B-0414 | Dense | 9.4B / 9.4B | `Q4_K_M` / `Q6_K` | Fast dense, 2 KV heads, 32k+ ctx |
| `qwen3-8b` | Qwen3-8B | Dense | 8B / 8B | `Q4_K_M` / `Q6_K` | Maximum speed, 100% VRAM fit |

---

## Quickstart

### 1. Install & Run 30-Second Setup (`spitha init`)

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (works identically on Linux and Windows).

**One-line global install** (from [github.com/ruffryder007007/spitha-agent](https://github.com/ruffryder007007/spitha-agent)):

```bash
uv tool install git+https://github.com/ruffryder007007/spitha-agent.git

# Interactive 30-second onboarding wizard (auto-discovers local llama-server / LM Studio / Ollama,
# configures LAN/Tailscale Gaming PC URL, optional lightweight agent identity, and theme):
spitha init

# Or non-interactive quick setup:
spitha init --yes --url http://192.168.1.50:8080 --name Atlas --user-name Alex --local
```

**Or clone and run from source:**

```bash
git clone https://github.com/ruffryder007007/spitha-agent.git
cd spitha-agent
uv sync
uv run spitha init
```

Verify the CLI works:

```bash
spitha --help      # or: uv run spitha --help
spitha profiles    # or: uv run spitha profiles
```

---

### 2. Set Up `llama-server` on Your Gaming PC

Spitha computes exact VRAM/RAM budgets and generates ready-to-run `llama-server` launcher scripts tuned for your RTX 4070 SUPER 12GB + 64GB DDR5 (or any custom `--vram` / `--ram` / `--threads` hardware):

#### Windows Gaming PC (PowerShell)

```powershell
# Inspect the VRAM/RAM plan and write start-llama-server.ps1
uv run spitha launch qwen3-coder-30b-a3b --ctx 16384 --kv q8_0 --host 0.0.0.0 --port 8080 --write-script ps1

# Edit the model path inside start-llama-server.ps1 (or pass your local .gguf directly):
uv run spitha launch D:\Models\Qwen3-Coder-30B-A3B-Q4_K_M.gguf --ctx 16384 --write-script ps1

# Launch llama-server on the Gaming PC
.\start-llama-server.ps1
```

#### Linux Gaming PC (Bash)

```bash
# Inspect the VRAM/RAM plan and write start-llama-server.sh
uv run spitha launch qwen3-coder-30b-a3b --ctx 16384 --kv q8_0 --host 0.0.0.0 --port 8080 --write-script sh

# Or inspect any local GGUF file directly (pure-Python GGUF header reader!)
uv run spitha launch /models/Qwen3-Coder-30B-A3B-Q4_K_M.gguf --write-script sh

chmod +x start-llama-server.sh
./start-llama-server.sh
```

> **Key flags Spitha sets for you automatically:**
> - `-ngl 99` + `--n-cpu-moe <N>` — keeps attention, shared experts, KV cache, and maximum routed experts in 12GB VRAM; offloads excess experts cleanly to 64GB DDR5.
> - `-fa on -ctk q8_0 -ctv q8_0` — Flash Attention + quantized KV cache cuts KV VRAM roughly in half with near-lossless accuracy.
> - `-np 1` — single parallel slot gives 100% of the context/KV VRAM budget to your active agent.
> - `--cache-reuse 256 --jinja --slots --metrics` — enables prefix cache reuse, proper tool-call templates, and live telemetry.

---

### Running Newly Released Models (Day-0 Hugging Face Support)

You never have to wait for a built-in profile update to run a brand-new open-weight release. Spitha dynamically discovers trending/new Hugging Face GGUF repos and inspects the exact GGUF header over HTTP `Range` (reading only the first ~512KB — **zero model download required**) to compute optimal 12GB VRAM + 64GB DDR5 `--n-cpu-moe` flags and emit ready-to-run `llama-server -hf ...` scripts:

```bash
# Discover trending or brand-new MoE GGUF models that fit your Gaming PC
uv run spitha discover --new --moe
uv run spitha discover "qwen3.5" --trending --limit 10

# Zero-download inspection + VRAM/RAM plan + launcher script from any HF repo
uv run spitha launch hf:unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF --write-script ps1

# Or pin an explicit quantization (including Unsloth Dynamic quants & multi-shard splits)
uv run spitha launch hf:unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL --write-script sh
```

> **Day-0 tip:** Brand-new architectures (e.g. newly released hybrid MoE/SSM models) require a recent `llama.cpp` build. Update on Windows with `winget upgrade ggml.llamacpp` (or grab the latest GitHub release), then run `spitha doctor` to confirm the running server's `build_info` and active model path.

---

### 3. Connect Over LAN or Tailscale

On your laptop or workstation (Linux or Windows), point Spitha at your Gaming PC's LAN or Tailscale IP:

```bash
# Option A: Environment variable
export SPITHA_URL="http://192.168.1.50:8080"   # or http://100.x.y.z:8080 (Tailscale)

# Option B: Create a config file (./spitha.toml or ~/.config/spitha/config.toml / %APPDATA%\spitha\config.toml)
uv run spitha config init
uv run spitha config show
```

On Windows PowerShell:

```powershell
$env:SPITHA_URL = "http://192.168.1.50:8080"
```

> **Firewall note (Windows Gaming PC):** When binding `--host 0.0.0.0 --port 8080`, allow TCP port `8080` on your Private/Tailscale network profile in Windows Defender Firewall (never expose port `8080` directly to the public internet; prefer Tailscale or local LAN).

---

### 4. Verify & Benchmark Your Setup

Check connectivity, latency, detected `n_ctx`, and slot configuration:

```bash
uv run spitha doctor --url http://192.168.1.50:8080
```

Run a multi-turn KV-cache benchmark to measure cold prefill vs. warm KV-cached TTFT, cache hit %, and generation tok/s — with automatic tuning advice:

```bash
uv run spitha bench --url http://192.168.1.50:8080 --turns 4
```

---

### 5. Start Chatting or Run One-Shot Tasks

Interactive TUI with **live rendered Markdown & syntax-highlighted code blocks**, compact thinking spinner (`Thinking… 1.8s` + `/think last`), 1-line tool badges, **pinned bottom status bar** (tok/s, KV hit %, visual context progress bar, epoch), dropdown slash-command autocomplete, multiline input (`Enter` sends, `Ctrl+J` or `Alt+Enter` inserts a newline), and **Omarchy auto-theming**:

```bash
uv run spitha chat --url http://192.168.1.50:8080

# Pick a built-in theme (or leave default "auto" to follow Omarchy's current theme on Linux)
uv run spitha chat --theme catppuccin   # auto | omarchy | tokyo-night | catppuccin | minimal | amber
```

One-shot non-interactive execution (great for scripts and pipelines):

```bash
uv run spitha ask "Inspect pyproject.toml and summarize the project dependencies" --url http://192.168.1.50:8080

# JSON output mode
uv run spitha ask "List all Python files under src/" --json
```

#### Interactive TUI Slash Commands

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

> **Omarchy Auto-Theming:** By default (`theme = "auto"` in `spitha.toml` or `SPITHA_THEME`), Spitha automatically reads `~/.config/omarchy/current/theme/colors.toml` on Linux to match your live desktop palette, falling back cleanly to `tokyo-night` on Windows or non-Omarchy systems.

---

## Managing Persistent Memory from CLI

```bash
uv run spitha memory add "Always prefer uv over pip in this repo" --category preference --pinned
uv run spitha memory search "uv"
uv run spitha memory list
uv run spitha memory stats
uv run spitha memory delete 1
```

---

## Configuration & Lazy MCP Servers

Run `spitha config init` to generate a `spitha.toml`. Example configuration with lazy-loaded MCP servers (zero prompt bloat until you actually invoke them):

```toml
[server]
base_url = "http://127.0.0.1:8080"
model = "local"
slot_id = 0
cache_prompt = true
backend = "auto"

[context]
n_ctx = 16384
compact_threshold = 0.75
max_tool_output_chars = 3000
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
- `SPITHA_URL` — `llama-server` base URL
- `SPITHA_MODEL` — model name
- `SPITHA_CTX` — context window size (`n_ctx`)
- `SPITHA_API_KEY` — optional Bearer API key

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
