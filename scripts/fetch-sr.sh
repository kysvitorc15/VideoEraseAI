#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SR_MODEL_URL="${SR_MODEL_URL:-https://huggingface.co/mlboydaisuke/coreml-zoo/resolve/main/realesrgan/RealESRGAN_x4.mlpackage.zip}"
SR_MODEL_SHA256="${SR_MODEL_SHA256:-fbb7dffb4e943d7d40c72f60bb712bb8d13aab1c9e4153206b3cfdb87a4ca8c8}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl --fail --location --retry 3 "$SR_MODEL_URL" -o "$tmp/model.zip"
echo "$SR_MODEL_SHA256  $tmp/model.zip" | shasum -a 256 -c -
unzip -q "$tmp/model.zip" -d "$tmp"
model=$(find "$tmp" \( -name '*.mlpackage' -o -name '*.mlmodel' \) -print -quit)
test -n "$model"
xcrun coremlcompiler compile "$model" "$tmp"
compiled=$(find "$tmp" -type d -name '*.mlmodelc' -print -quit)
test -n "$compiled"
rm -rf Resources/SuperResolution.mlmodelc
cp -R "$compiled" Resources/SuperResolution.mlmodelc
