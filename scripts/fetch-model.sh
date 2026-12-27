#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl --fail --location --retry 3 'https://huggingface.co/massimoYao/supershot-lama-coreml/resolve/main/LaMa.mlpackage.zip' -o "$tmp/model.zip"
echo "b57b8451a1a86c00aea52d75230fb5f49d3076eec67403192758c9d2b59c0e69  $tmp/model.zip" | shasum -a 256 -c -
unzip -q "$tmp/model.zip" -d "$tmp"
model=$(find "$tmp" -type d -name LaMa.mlpackage -print -quit)
test -n "$model"
xcrun coremlcompiler compile "$model" "$tmp"
test -d "$tmp/LaMa.mlmodelc"
rm -rf Resources/Inpaint.mlmodelc
cp -R "$tmp/LaMa.mlmodelc" Resources/Inpaint.mlmodelc
