#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
app="staging/var/jb/Applications/VideoEraseAI.app"
mkdir -p "$app"
cp -R Resources/. "$app/"
sdk="$(xcrun --sdk iphoneos --show-sdk-path)"
xcrun --sdk iphoneos clang -target arm64-apple-ios17.0 -isysroot "$sdk" \
  -fobjc-arc -fblocks -O2 -Wno-deprecated-declarations main.m \
  -framework UIKit -framework Foundation -framework AVFoundation -framework CoreMedia -framework CoreImage \
  -framework CoreML -framework Vision -framework Photos -framework PhotosUI -framework UniformTypeIdentifiers -framework CoreVideo -framework CoreGraphics \
  -o "$app/VideoEraseAI"
/usr/bin/codesign --force --sign - --timestamp=none "$app/VideoEraseAI"
/usr/bin/codesign --verify "$app/VideoEraseAI"
file "$app/VideoEraseAI"
python3 scripts/package-direct.py
ar -t packages/*.deb
