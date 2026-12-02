#!/bin/zsh
# Сборка .app на целевом Mac (этап 7). Запускать НА MAC, не на Windows.
# Шаги: venv arm64 → веса → XcodeGen → xcodebuild → упаковка ресурсов → ad-hoc подпись.
set -euo pipefail
cd "$(dirname "$0")"

# 1. Изолированный Python arm64 внутри ресурсов
python3 -m venv Resources/python
Resources/python/bin/pip install --upgrade pip
Resources/python/bin/pip install numpy onnx-asr onnxruntime jiwer psutil huggingface_hub

# 2. Однократная загрузка весов (позже приложение работает офлайн)
Resources/python/bin/python download_weights.py || true

# 3. Код воркера внутрь ресурсов
mkdir -p Resources/transcriber
cp -R ../transcriber/transcriber Resources/transcriber/
cp run_worker.py Resources/transcriber/
cp ../transcriber/download_weights.py Resources/transcriber/

# 4. LGPL-сборка ffmpeg arm64 (не GPL!) — см. README.md §Лицензии
mkdir -p Resources/ffmpeg/bin
if [[ ! -x Resources/ffmpeg/bin/ffmpeg ]]; then
  echo "Положите arm64 LGPL-сборку ffmpeg/ffprobe в Resources/ffmpeg/bin (см. README)" >&2
fi

# 5. Генерация Xcode-проекта и сборка
xcodegen generate
xcodebuild -project Transcriber.xcodeproj -scheme Transcriber \
  -configuration Release -destination 'generic/platform=macOS' build

# 6. Копирование .app и ad-hoc подпись (Developer ID + notarization — для распространения)
APP=$(find build/Build/Products/Release -maxdepth 1 -name 'Transcriber.app')
ditto "$APP" ../dist/Transcriber.app
codesign -s - --deep ../dist/Transcriber.app
echo "Готово: dist/Transcriber.app (ad-hoc подпись; для распространения нужен Developer ID + notarytool)"
