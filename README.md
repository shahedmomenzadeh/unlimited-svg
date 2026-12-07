# Unlimited SVG · Local Studio

Local implementation of the [akhaliq/Unlimited-SVG-ZeroGPU](https://huggingface.co/spaces/akhaliq/Unlimited-SVG-ZeroGPU/tree/main) Hugging Face Space running [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) directly on your machine with PyTorch + Transformers + Gradio.

## Features

- **Full Studio Web UI** (`app.py` + `index.html`):
  - Drag & drop, paste, or browse any image (or click **Try the sample image**).
  - Browser-side `2048 × 2048` aspect-preserving gray-canvas preprocessing (`ImageOps.pad` equivalent, alpha flattened onto white).
  - Live incremental SVG preview while tokens stream, live editable SVG source pane, and drawing timelapse **Replay** with WebM export.
  - Temperature presets (`0`, `0.3`, `0.5`, `0.8`), token budget selector, auto-continue takes, and working **Stop** cancellation (`/api/cancel`).
- **VRAM-Aware Loading** (`svg_engine.py`):
  - `auto` (default): selects `fast-int8` on CUDA GPUs with >= 5 GiB free VRAM (streaming weight loader with < 0.5 GB peak CPU RAM, stacked per-channel INT8 MoE experts, `LlamaSdpaAttention`, fused QKV/shared projections, and bucketed CUDA Graphs), `4bit` NF4 when 3.5–5 GiB is free, and `bf16-offload` otherwise.
  - Override via `UNLIMITED_SVG_MODE=auto|fast-int8|4bit|8bit|bf16|bf16-offload|cpu`.
- **CLI Inference** (`infer.py`):
  - Convert any image to a validated `.svg` directly from the terminal.

## Setup

Dependencies are managed with `uv` inside `unlimited-svg/.venv`:

```powershell
cd unlimited-svg
uv sync --link-mode=copy
```

## Running the Studio Web App

```powershell
cd unlimited-svg
.\.venv\Scripts\python.exe app.py
```

Then open [http://127.0.0.1:7860](http://127.0.0.1:7860).

Optional environment variables:
- `UNLIMITED_SVG_HOST` (default `127.0.0.1`)
- `UNLIMITED_SVG_PORT` (default `7860`)
- `UNLIMITED_SVG_MODE` (`auto`, `fast-int8`, `4bit`, `8bit`, `bf16`, `bf16-offload`, `cpu`)
- `UNLIMITED_SVG_MODEL` (default `baidu/Unlimited-SVG`)

## Running CLI Inference

```powershell
cd unlimited-svg
.\.venv\Scripts\python.exe infer.py assets\sample.png -o output.svg
```
