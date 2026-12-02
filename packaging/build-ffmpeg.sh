#!/usr/bin/env bash
set -euo pipefail

version=7.1.6
target="$PWD/packaging/vendor/ffmpeg"
build_dir="$(mktemp -d)"
trap 'rm -rf "$build_dir"' EXIT
mkdir -p "$target/bin" "$target/licenses"

archive="ffmpeg-$version.tar.xz"
curl -fL --retry 3 "https://ffmpeg.org/releases/$archive" -o "$build_dir/$archive"
cp "$build_dir/$archive" "$target/licenses/"
cp packaging/build-ffmpeg.sh "$target/licenses/"
tar -xJf "$build_dir/$archive" -C "$build_dir"
cd "$build_dir/ffmpeg-$version"
cp COPYING.LGPLv2.1 "$target/licenses/"

extra=()
suffix=""
if [[ ${MSYSTEM:-} == UCRT64 ]]; then
  extra+=(--target-os=mingw32 --arch=x86_64 --extra-ldflags=-static)
  suffix=".exe"
fi
./configure --disable-gpl --disable-nonfree --disable-autodetect --disable-doc \
  --disable-debug --disable-ffplay --disable-network --disable-x86asm \
  --disable-encoders --enable-encoder=pcm_s16le "${extra[@]}"
jobs="$(getconf _NPROCESSORS_ONLN || echo 2)"
make -j "$jobs" "ffmpeg$suffix" "ffprobe$suffix"
for tool in ffmpeg ffprobe; do
  if [[ -f "$tool.exe" ]]; then
    cp "$tool.exe" "$target/bin/"
  else
    cp "$tool" "$target/bin/"
  fi
done
