"""Local Studio server for baidu/Unlimited-SVG (adapted from akhaliq/Unlimited-SVG-ZeroGPU)."""

from __future__ import annotations

import json
import os
import threading
import traceback
import uuid
from pathlib import Path
from typing import Iterator

os.environ.setdefault("GRADIO_SSR_MODE", "false")

import gradio as gr
import requests
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image, ImageOps

from svg_engine import (
    CONTEXT,
    DEFAULT_MAX_NEW_TOKENS,
    INPUT_RESOLUTION,
    MODEL_ID,
    PROMPT,
    UnlimitedSVGEngine,
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
SAMPLE_PATH = BASE_DIR / "assets" / "sample.png"
SAMPLE_URL = "https://huggingface.co/spaces/baidu/Unlimited-SVG/resolve/main/web/static/sample.png"
MAX_UPLOAD_BYTES = 32 * 1024 * 1024

engine = UnlimitedSVGEngine(model_id=MODEL_ID)


def _load_engine_bg() -> None:
    try:
        engine.load()
    except Exception as exc:
        traceback.print_exc()
        engine.load_error = f"{type(exc).__name__}: {exc}"


if os.environ.get("UNLIMITED_SVG_LAZY_LOAD", "0") != "1":
    threading.Thread(target=_load_engine_bg, daemon=True).start()

app = gr.Server(title="Unlimited SVG · Local Studio")


@app.api(name="generate", stream_every=0, concurrency_limit=None)
def generate(
    image_path: str = "",
    temperature: float = 0.0,
    max_tokens: int = 0,
    partial_svg: str = "",
    data: dict | list | None = None,
) -> Iterator[str]:
    """Stream SVG generation over Gradio's /gradio_api/call/v2/generate SSE route."""
    if data is not None:
        if isinstance(data, dict):
            image_path = data.get("image_path", image_path)
            if "temperature" in data:
                temperature = data["temperature"]
            if "max_tokens" in data:
                max_tokens = data["max_tokens"]
            if "partial_svg" in data:
                partial_svg = data["partial_svg"]
        elif isinstance(data, list) and data:
            if data[0] is not None:
                image_path = str(data[0])
            if len(data) > 1 and data[1] is not None:
                temperature = float(data[1])
            if len(data) > 2 and data[2]:
                max_tokens = int(data[2])
            if len(data) > 3 and data[3]:
                partial_svg = str(data[3])

    if isinstance(image_path, dict):
        image_path = image_path.get("path") or ""
    if not isinstance(image_path, str) or not image_path:
        yield json.dumps({"error": "No uploaded image found — drop an image first."})
        return

    path = Path(image_path)
    if not path.is_file():
        yield json.dumps({"error": "No uploaded image found — drop an image first."})
        return

    if not engine.ready:
        msg = engine.load_error or "Model is still loading into memory — please wait a moment and try again."
        yield json.dumps({"error": msg})
        return

    normalized = UPLOAD_DIR / f"norm-{uuid.uuid4().hex}.jpg"
    try:
        with Image.open(path) as img:
            ImageOps.exif_transpose(img).convert("RGB").save(normalized, "JPEG", quality=95)
    except Exception as exc:
        yield json.dumps({
            "error": f"The image could not be read — upload it again. ({type(exc).__name__}: {str(exc)[:200]})",
        })
        return

    try:
        for item in engine.stream_generate(
            str(normalized),
            temperature=float(temperature or 0.0),
            max_tokens=int(max_tokens or 0),
            partial_svg=partial_svg or "",
        ):
            yield json.dumps(item)
    except Exception as exc:
        yield json.dumps({
            "error": f"Generation failed: {type(exc).__name__}: {str(exc)[:300]}",
            "traceback": traceback.format_exc()[-4000:],
        })


@app.post("/upload")
async def upload(request: Request):
    """Accept the browser-prepared 2048x2048 JPEG blob and return a local file path."""
    content = await request.body()
    if len(content) == 0:
        raise HTTPException(400, "Empty upload.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The image exceeds 32 MB.")
    name = f"{uuid.uuid4().hex}.jpg"
    target = UPLOAD_DIR / name
    target.write_bytes(content)
    return JSONResponse({"url": f"/uploads/{name}", "path": str(target)})


@app.get("/uploads/{name}")
async def serve_upload(name: str):
    safe = (UPLOAD_DIR / name).resolve()
    if not str(safe).startswith(str(UPLOAD_DIR.resolve())) or not safe.is_file():
        raise HTTPException(404, "Not found.")
    return FileResponse(safe)


@app.get("/api/sample")
async def sample():
    """Serve the local sample image (downloading & caching once if missing)."""
    if not SAMPLE_PATH.is_file():
        SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(SAMPLE_URL, timeout=30)
        resp.raise_for_status()
        SAMPLE_PATH.write_bytes(resp.content)
    return FileResponse(SAMPLE_PATH, media_type="image/png")


@app.post("/api/cancel")
async def cancel():
    """Abort an active generation stream."""
    engine.cancel()
    return JSONResponse({"cancelled": True})


@app.get("/api/status")
async def status():
    return JSONResponse({
        "online": engine.ready,
        "error": engine.load_error,
        "device_label": engine.device_label,
        "mode": engine.active_mode,
        "hardware": engine.hardware,
        "model": MODEL_ID,
        "prompt": PROMPT,
        "context": CONTEXT,
        "input_resolution": INPUT_RESOLUTION,
        "default_max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
    })


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse((BASE_DIR / "index.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    host = os.environ.get("UNLIMITED_SVG_HOST", "127.0.0.1")
    port = int(os.environ.get("UNLIMITED_SVG_PORT", "7860"))
    app.launch(server_name=host, server_port=port, show_error=True)
