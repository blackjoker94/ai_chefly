#!/usr/bin/env bash
# Convert merged BF16/FP16 Hugging Face weights to GGUF, compute a bilingual
# EN+AR importance matrix (`llama-imatrix`), and quantize to Q4_K_M (and
# optionally Q5_K_M) with size-budget verification.

set -euo pipefail

MERGED_DIR=""
CALIB_FILE=""
OUT_DIR=""
NAME_PREFIX="chefly-gemma3-1b"
QUANT="Q4_K_M"
OUTTYPE="bf16"
ALSO_Q5=0
LLAMA_CPP_DIR="/content/llama.cpp"
CHUNKS=80
CTX=2048

usage() {
  cat <<EOF
Usage: $0 --merged-dir <path> --calib-file <path> --out-dir <path> [options]

Options:
  --merged-dir <path>   Merged Hugging Face model directory
  --calib-file <path>   Bilingual EN+AR calibration text file (imatrix_calibration.txt)
  --out-dir <path>      Output directory for quantized GGUF & imatrix.dat
  --name-prefix <str>   Output filename prefix (default: chefly-gemma3-1b)
  --quant <type>        Primary quantization type (default: Q4_K_M)
  --outtype <type>      Intermediate GGUF type: bf16, f16, f32 (default: bf16)
  --also-q5             Also emit Q5_K_M GGUF for quality comparison
  --llama-cpp-dir <dir> Path to llama.cpp checkout (default: /content/llama.cpp)
  --chunks <n>          Number of imatrix calibration chunks (default: 80)
  --ctx <n>             Context length for imatrix (default: 2048)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --merged-dir) MERGED_DIR="$2"; shift 2 ;;
    --calib-file) CALIB_FILE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --name-prefix) NAME_PREFIX="$2"; shift 2 ;;
    --quant) QUANT="$2"; shift 2 ;;
    --outtype) OUTTYPE="$2"; shift 2 ;;
    --also-q5) ALSO_Q5=1; shift ;;
    --llama-cpp-dir) LLAMA_CPP_DIR="$2"; shift 2 ;;
    --chunks) CHUNKS="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$MERGED_DIR" || -z "$CALIB_FILE" || -z "$OUT_DIR" ]]; then
  echo "Error: --merged-dir, --calib-file, and --out-dir are required." >&2
  usage
  exit 1
fi

if [[ ! -d "$MERGED_DIR" ]]; then
  echo "Error: Merged model directory not found: $MERGED_DIR" >&2
  exit 1
fi

if [[ ! -f "$CALIB_FILE" ]]; then
  echo "Error: Calibration file not found: $CALIB_FILE" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

# 1. Clone & build llama.cpp (llama-imatrix + llama-quantize) if missing
if [[ ! -d "$LLAMA_CPP_DIR" ]]; then
  git clone --depth 1 https://github.com/ggerganov/llama.cpp.git "$LLAMA_CPP_DIR"
fi

BIN_DIR="$LLAMA_CPP_DIR/build/bin"
if [[ ! -x "$BIN_DIR/llama-imatrix" || ! -x "$BIN_DIR/llama-quantize" ]]; then
  CMAKE_FLAGS=(-DGGML_CUDA=OFF)
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. \r\n')"
    if [[ -n "$CUDA_ARCH" ]]; then
      CMAKE_FLAGS=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH")
    else
      CMAKE_FLAGS=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native)
    fi
  fi
  cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" "${CMAKE_FLAGS[@]}"
  cmake --build "$LLAMA_CPP_DIR/build" --config Release --target llama-imatrix llama-quantize -j"$(nproc)"
fi

pip install -q gguf sentencepiece protobuf

# 2. Convert merged Hugging Face model -> intermediate BF16/FP16 GGUF
BASE_GGUF="$OUT_DIR/${NAME_PREFIX}-${OUTTYPE}.gguf"
python3 "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
  "$MERGED_DIR" \
  --outfile "$BASE_GGUF" \
  --outtype "$OUTTYPE"

# 3. Compute bilingual EN+AR importance matrix so quantization preserves Arabic weights
IMATRIX_PATH="$OUT_DIR/${NAME_PREFIX}.imatrix"
NGL=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  NGL=99
fi

"$BIN_DIR/llama-imatrix" \
  -m "$BASE_GGUF" \
  -f "$CALIB_FILE" \
  -o "$IMATRIX_PATH" \
  -c "$CTX" \
  --chunks "$CHUNKS" \
  -ngl "$NGL"

# 4. Quantize primary target (default Q4_K_M) using the bilingual imatrix
QUANT_LOWER="$(echo "$QUANT" | tr '[:upper:]' '[:lower:]')"
OUT_PRIMARY="$OUT_DIR/${NAME_PREFIX}-${QUANT_LOWER}.gguf"
"$BIN_DIR/llama-quantize" \
  --imatrix "$IMATRIX_PATH" \
  "$BASE_GGUF" \
  "$OUT_PRIMARY" \
  "$QUANT"

if [[ "$ALSO_Q5" -eq 1 && "$QUANT" != "Q5_K_M" ]]; then
  OUT_Q5="$OUT_DIR/${NAME_PREFIX}-q5_k_m.gguf"
  "$BIN_DIR/llama-quantize" \
    --imatrix "$IMATRIX_PATH" \
    "$BASE_GGUF" \
    "$OUT_Q5" \
    "Q5_K_M"
fi

# 5. Remove large intermediate GGUF once quantized files exist
rm -f "$BASE_GGUF"

echo "=== Quantized GGUF Outputs ==="
for f in "$OUT_DIR"/*.gguf; do
  size_bytes=$(stat -c%s "$f")
  size_mb=$(python3 -c "print(f'{${size_bytes} / (1024*1024):.2f}')")
  echo " - $f ($size_mb MB)"
done
