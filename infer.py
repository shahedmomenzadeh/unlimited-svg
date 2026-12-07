"""CLI script for local baidu/Unlimited-SVG image-to-SVG inference."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from svg_engine import DEFAULT_MAX_NEW_TOKENS, MODEL_ID, UnlimitedSVGEngine, prepare_image_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert an image to SVG locally using baidu/Unlimited-SVG.")
    parser.add_argument("image", type=Path, help="Path to input image (PNG, JPG, WEBP, etc.)")
    parser.add_argument("-o", "--output", type=Path, default=Path("output.svg"), help="Output SVG path")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="Max new tokens")
    parser.add_argument(
        "--mode",
        choices=["auto", "fast-int8", "4bit", "8bit", "bf16", "bf16-offload", "mps-int8", "cpu-int8", "cpu-fp32", "cpu"],
        default="auto",
        help="Precision/offload mode (default: auto)",
    )
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model ID or local path")
    args = parser.parse_args()

    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    engine = UnlimitedSVGEngine(model_id=args.model, mode=args.mode)
    engine.load()

    chunks: list[str] = []
    with TemporaryDirectory() as tmpdir:
        prepared = prepare_image_file(args.image, Path(tmpdir) / "input.png")
        for event in engine.stream_generate(
            str(prepared),
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        ):
            if "add" in event:
                chunks.append(event["add"])

    raw = "".join(chunks)
    raw_path = args.output.with_suffix(".txt")
    raw_path.write_text(raw, encoding="utf-8")

    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if match is None:
        raise RuntimeError(f"Incomplete SVG output; raw text saved to {raw_path}")

    svg = match.group()
    ElementTree.fromstring(svg)
    args.output.write_text(svg, encoding="utf-8")
    print(f"Saved valid SVG ({len(svg)} bytes) to {args.output}")


if __name__ == "__main__":
    main()
