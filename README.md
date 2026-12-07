# Unlimited SVG · Local Studio

Local implementation of the [akhaliq/Unlimited-SVG-ZeroGPU](https://huggingface.co/spaces/akhaliq/Unlimited-SVG-ZeroGPU/tree/main) Hugging Face Space running [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) directly on your machine with PyTorch, Transformers, and Gradio.

## Features

- **Full Studio Web UI** (`app.py` + `index.html`):
  - Drag & drop, paste, or browse any image (or click **Try the sample image**).
  - Browser-side `2048 × 2048` aspect-preserving gray-canvas preprocessing (`ImageOps.pad` equivalent, alpha flattened onto white).
  - Live incremental SVG preview while tokens stream, live editable SVG source pane, and drawing timelapse **Replay** with WebM export.
  - Temperature presets (`0`, `0.3`, `0.5`, `0.8`), token budget selector, auto-continue takes, and working **Stop** cancellation (`/api/cancel`).
- **Automatic Hardware Detection & VRAM/RAM-Aware Loading** (`svg_engine.py`):
  - `auto` (default) inspects your available GPU VRAM, system RAM, CUDA / Apple MPS support, and `bitsandbytes` availability at startup and selects the best mode automatically:
    - **CUDA GPU (>= 5.0 GiB free VRAM)** → `fast-int8` (streaming weight loader with < 0.5 GB peak CPU RAM overhead, stacked per-channel INT8 MoE experts, `LlamaSdpaAttention`, fused QKV/shared projections, and bucketed CUDA Graphs; ~78–80 tok/s on RTX 4060).
    - **CUDA GPU (3.5–5.0 GiB free VRAM + `bitsandbytes`)** → `4bit` NF4 (~2.6 GiB loaded, ~3.8 GiB peak VRAM).
    - **CUDA GPU (2.5–3.5 GiB free VRAM + >= 7 GiB free RAM)** → `bf16-offload` (GPU/CPU layer split).
    - **Apple Silicon (MPS + >= 6 GiB free RAM)** → `mps-int8` (stacked INT8 MoE on Metal).
    - **CPU-only / Low-VRAM fallback** → `cpu-int8` (streams weights directly to CPU in `float32` compute + stacked INT8 MoE, ~5.2 GB RAM, with `.cuda()` calls safely redirected to CPU).
  - Override via `UNLIMITED_SVG_MODE=auto|fast-int8|4bit|8bit|bf16|bf16-offload|mps-int8|cpu-int8|cpu-fp32|cpu`.
- **CLI Inference** (`infer.py`):
  - Convert any image to a validated `.svg` directly from the terminal.

## Prerequisites

- **Python 3.12** (`>=3.12,<3.13`, required by the pinned `transformers==4.46.3` / `gradio==6.13.0` stack).
- **[`uv`](https://docs.astral.sh/uv/)** (recommended) or standard `python -m venv` + `pip`.
- **Disk space**: ~7 GB free for the `baidu/Unlimited-SVG` weights (downloaded automatically on first launch into your Hugging Face cache).
- **Hardware**: An **NVIDIA GPU with >= 8 GB VRAM** is strongly recommended (`fast-int8` runs at ~78–80 tok/s with ~5.3 GiB peak VRAM on an 8 GB RTX 4060). macOS and CPU-only machines do not use CUDA (`pytorch-cu130`) wheels.

### Install `uv` (if not already installed)

- **Linux / macOS**:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell)**:
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

## Clone the Repository

```bash
git clone https://github.com/shahedmomenzadeh/unlimited-svg.git
cd unlimited-svg
```

## Setup by Operating System

### Linux (NVIDIA GPU, CUDA 13.0)

Using `uv` (recommended):

```bash
uv sync
```

Or using `venv` + `pip`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu130 \
  torch torchvision transformers==4.46.3 tokenizers==0.20.3 \
  safetensors==0.8.0 huggingface-hub==0.36.0 accelerate==1.16.0 \
  bitsandbytes>=0.45.0 einops==0.8.2 addict==2.4.0 easydict==1.14 \
  matplotlib requests==2.34.2 gradio==6.13.0 hf-transfer>=0.1.9
```

> **Older NVIDIA drivers (CUDA 12.x):** if your driver does not support CUDA 13.0 wheels, replace `cu130` with `cu124` in `pyproject.toml` (or in the `--extra-index-url` above) before installing.

### Windows (NVIDIA GPU, CUDA 13.0)

Using `uv` in PowerShell (recommended; `--link-mode=copy` avoids hardlink warnings across drives):

```powershell
uv sync --link-mode=copy
```

Or using `venv` + `pip`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --extra-index-url https://download.pytorch.org/whl/cu130 `
  torch torchvision transformers==4.46.3 tokenizers==0.20.3 `
  safetensors==0.8.0 huggingface-hub==0.36.0 accelerate==1.16.0 `
  bitsandbytes>=0.45.0 einops==0.8.2 addict==2.4.0 easydict==1.14 `
  matplotlib requests==2.34.2 gradio==6.13.0 hf-transfer>=0.1.9
```

### macOS (Apple Silicon / Intel) & CPU-only Linux / Windows

`pyproject.toml` pins CUDA 13.0 PyTorch wheels (`pytorch-cu130`), which are not available on macOS. Create a Python 3.12 virtual environment and install standard PyPI wheels instead:

- **macOS / Linux (CPU)**:
  ```bash
  python3.12 -m venv .venv
  source .venv/bin/activate
  pip install torch torchvision transformers==4.46.3 tokenizers==0.20.3 \
    safetensors==0.8.0 huggingface-hub==0.36.0 accelerate==1.16.0 \
    einops==0.8.2 addict==2.4.0 easydict==1.14 matplotlib \
    requests==2.34.2 gradio==6.13.0 hf-transfer>=0.1.9
  ```
- **Windows (CPU-only, PowerShell)**:
  ```powershell
  py -3.12 -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install torch torchvision transformers==4.46.3 tokenizers==0.20.3 `
    safetensors==0.8.0 huggingface-hub==0.36.0 accelerate==1.16.0 `
    einops==0.8.2 addict==2.4.0 easydict==1.14 matplotlib `
    requests==2.34.2 gradio==6.13.0 hf-transfer>=0.1.9
  ```

> **Note for macOS / CPU users:** `auto` mode automatically detects Apple MPS (`mps-int8`) or CPU-only machines (`cpu-int8`) and redirects upstream `modeling_unlimitedsvg.py` `.cuda()` calls to your active device. CPU-only execution uses ~5.2 GB RAM (~32s prefill + ~6 tok/s decode observed on x86 CPU), so it works reliably without a GPU, though CUDA GPUs are much faster.

## Running the Studio Web App

- **Linux / macOS**:
  ```bash
  ./.venv/bin/python app.py
  ```
- **Windows (PowerShell)**:
  ```powershell
  .\.venv\Scripts\python.exe app.py
  ```

Then open [http://127.0.0.1:7860](http://127.0.0.1:7860) in your browser.

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `UNLIMITED_SVG_HOST` | `127.0.0.1` | Bind address (`0.0.0.0` to expose on LAN) |
| `UNLIMITED_SVG_PORT` | `7860` | Server port |
| `UNLIMITED_SVG_MODE` | `auto` | `auto`, `fast-int8`, `4bit`, `8bit`, `bf16`, `bf16-offload`, `mps-int8`, `cpu-int8`, `cpu-fp32`, `cpu` |
| `UNLIMITED_SVG_MODEL` | `baidu/Unlimited-SVG` | Hugging Face model ID or local directory |

Examples:
- **Linux / macOS (bash/zsh)**:
  ```bash
  UNLIMITED_SVG_PORT=8080 UNLIMITED_SVG_MODE=fast-int8 ./.venv/bin/python app.py
  ```
- **Windows (PowerShell)**:
  ```powershell
  $env:UNLIMITED_SVG_PORT="8080"; $env:UNLIMITED_SVG_MODE="fast-int8"; .\.venv\Scripts\python.exe app.py
  ```

## Running CLI Inference

- **Linux / macOS**:
  ```bash
  ./.venv/bin/python infer.py assets/sample.png -o output.svg
  ```
- **Windows (PowerShell)**:
  ```powershell
  .\.venv\Scripts\python.exe infer.py assets\sample.png -o output.svg
  ```
