#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SR_MODEL_URL="${SR_MODEL_URL:-https://huggingface.co/massimoYao/supershot-realesrgan-coreml/resolve/main/RealESRGAN_x4.mlpackage.zip}"
SR_MODEL_SHA256="${SR_MODEL_SHA256:-5fd9d7ea7e6187ffb53a1125d5b20f3e76503e89f994aebf189d965977afdda5}"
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
