#!/usr/bin/env bash
set -euo pipefail

version=$1
arch=$2
[[ "$(uname -m)" == "$arch" ]]
export MACOSX_DEPLOYMENT_TARGET=14.0
stage="$PWD/dist/dmg"
app="$stage/Transcriber.app"
contents="$app/Contents"
mkdir -p "$contents/MacOS" "$contents/Resources" installers

swiftc -parse-as-library -swift-version 5 -O \
  -target "$arch-apple-macos14.0" mac/TranscriberApp/*.swift -o "$contents/MacOS/Transcriber"
cat > "$contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>Transcriber</string>
  <key>CFBundleIdentifier</key><string>local.transcriber.app</string>
  <key>CFBundleName</key><string>Transcriber</string>
  <key>CFBundleDisplayName</key><string>Транскрибатор</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF
plutil -lint "$contents/Info.plist"

worker="$contents/Resources/TranscriberWorker"
ditto dist/TranscriberWorker "$worker"
ditto packaging/vendor/ffmpeg/bin "$worker/ffmpeg"
ditto packaging/vendor/ffmpeg/licenses "$contents/Resources/licenses/ffmpeg"
cp LICENSE "$contents/Resources/licenses/"
codesign --force --deep --sign - "$app"
codesign --verify --deep --strict "$app"
for binary in "$contents/MacOS/Transcriber" "$worker/TranscriberWorker" "$worker/ffmpeg/ffmpeg"; do
  actual_arch="$(lipo -archs "$binary")"
  if [[ "$actual_arch" != "$arch" ]]; then
    echo "Unexpected architecture in $binary: $actual_arch" >&2
    exit 1
  fi
done
ln -s /Applications "$stage/Applications"

image="installers/Transcriber-$version-macOS-$arch.dmg"
hdiutil create -volname Transcriber -srcfolder "$stage" -format UDZO "$image"
hdiutil verify "$image"
mount="$(mktemp -d)"
hdiutil attach -readonly -nobrowse -mountpoint "$mount" "$image"
trap 'hdiutil detach "$mount"; rmdir "$mount"' EXIT
mounted_app="$mount/Transcriber.app"
codesign --verify --deep --strict "$mounted_app"
"$mounted_app/Contents/Resources/TranscriberWorker/TranscriberWorker" --verify-runtime
