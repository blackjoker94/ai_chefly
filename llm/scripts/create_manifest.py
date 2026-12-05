"""Generate ``exports/llm/model_manifest.json`` with SHA-256 checksum for Flutter."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_BUDGET_MB = 1126.4  # 1.1 GB budget from PLAN.md


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a model binary in streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    model_path: Path,
    download_url: str,
    model_id: str = "chefly-chef-llm",
    version: str = "1.0.0",
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    quantization: str = "Q4_K_M",
    model_format: str = "gguf",
    min_ram_gb: int = 4,
    context_length: int = 2048,
    chat_template: str = "chatml",
) -> dict[str, Any]:
    """Create a validated manifest dict for Chefly's ``ModelDownloadManager``."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Quantized model file not found: {model_path}")

    size_bytes = model_path.stat().st_size
    size_mb = round(size_bytes / (1024 * 1024), 2)
    sha256 = compute_sha256(model_path)

    return {
        "schema_version": 1,
        "model_id": model_id,
        "version": version,
        "base_model": base_model,
        "quantization": quantization,
        "format": model_format,
        "filename": model_path.name,
        "download_url": download_url,
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "within_size_budget": size_mb <= MAX_BUDGET_MB,
        "sha256": sha256,
        "min_ram_gb": min_ram_gb,
        "context_length": context_length,
        "chat_template": chat_template,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for create_manifest."""
    parser = argparse.ArgumentParser(
        description="Compute SHA-256 and write model_manifest.json for Chefly."
    )
    parser.add_argument("--model", type=Path, required=True, help="Path to .gguf or .task file.")
    parser.add_argument("--download-url", required=True, help="Public Hugging Face resolve URL.")
    parser.add_argument("--out", type=Path, required=True, help="Destination model_manifest.json path.")
    parser.add_argument("--model-id", default="chefly-chef-llm")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--quantization", default="Q4_K_M")
    parser.add_argument("--format", dest="model_format", default="gguf")
    parser.add_argument("--min-ram-gb", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--chat-template", default="chatml")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        manifest = build_manifest(
            model_path=args.model,
            download_url=args.download_url,
            model_id=args.model_id,
            version=args.version,
            base_model=args.base_model,
            quantization=args.quantization,
            model_format=args.model_format,
            min_ram_gb=args.min_ram_gb,
            context_length=args.context_length,
            chat_template=args.chat_template,
        )
    except Exception as exc:  # pragma: no cover
        print(f"Manifest error: {exc}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0 if manifest["within_size_budget"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
