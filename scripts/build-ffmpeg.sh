#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
curl -fsSL --retry 3 https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz -o ffmpeg.tar.xz
tar xf ffmpeg.tar.xz
cd ffmpeg-7.1.1
sdk="$(xcrun --sdk iphoneos --show-sdk-path)"
./configure --prefix="$root/ffmpeg-ios" --target-os=darwin --arch=aarch64 --enable-cross-compile --cc="$(xcrun --sdk iphoneos --find clang)" --sysroot="$sdk" --extra-cflags="-target arm64-apple-ios17.0" --extra-ldflags="-target arm64-apple-ios17.0" --disable-programs --disable-doc --disable-network --disable-autodetect --disable-avdevice --disable-avfilter --disable-swresample --disable-asm --disable-shared --enable-static --disable-everything --enable-protocol=file --enable-demuxer=mov --enable-decoder=h264,hevc,mpeg4,mjpeg,prores --enable-parser=h264,hevc,mpeg4video --enable-avformat --enable-avcodec --enable-swscale --enable-avutil
make -j4
make install
mkdir -p "$root/Resources/licenses"
cp COPYING.LGPLv2.1 "$root/Resources/licenses/FFmpeg-LGPL.txt"
