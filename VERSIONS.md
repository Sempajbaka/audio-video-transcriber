# VERSIONS.md — зафиксированные версии, хеши весов, лицензии (этап 8, задача 5)

Дата фиксации: 2026-11-20 · Среда: Windows-11-10.0.26300-SP0

## Библиотеки

- onnx-asr == 0.12.0
- onnxruntime == 1.32.0
- numpy == 2.5.5
- jiwer == 4.0.0
- psutil == 7.2.2
- huggingface-hub == 2.4.0
- scikit-learn == 1.9.1
- scipy == 1.18.1
- ffmpeg/ffprobe: 9.0.2-essentials_build-www.gyan.dev (GPL, dev-only)

## Веса моделей (фактические файлы в HF-кеше)

- `models--istupakov--gigaam-v3-onnx\snapshots\322c3b29492673eb7d0b434bfa9dfb8653e34d02\v3_e2e_rnnt_decoder.int8.onnx` — 1.1 МБ — SHA256 `89014e134865615b…`
- `models--istupakov--gigaam-v3-onnx\snapshots\322c3b29492673eb7d0b434bfa9dfb8653e34d02\v3_e2e_rnnt_decoder.onnx` — 4.4 МБ — SHA256 `7b0a16d67fd2cb37…`
- `models--istupakov--gigaam-v3-onnx\snapshots\322c3b29492673eb7d0b434bfa9dfb8653e34d02\v3_e2e_rnnt_encoder.int8.onnx` — 214.2 МБ — SHA256 `4e0e076a6076cd11…`
- `models--istupakov--gigaam-v3-onnx\snapshots\322c3b29492673eb7d0b434bfa9dfb8653e34d02\v3_e2e_rnnt_encoder.onnx` — 844.1 МБ — SHA256 `cd60b3764a832e85…`
- `models--istupakov--gigaam-v3-onnx\snapshots\322c3b29492673eb7d0b434bfa9dfb8653e34d02\v3_e2e_rnnt_joint.int8.onnx` — 0.7 МБ — SHA256 `ade116563dbf66e5…`
- `models--istupakov--gigaam-v3-onnx\snapshots\322c3b29492673eb7d0b434bfa9dfb8653e34d02\v3_e2e_rnnt_joint.onnx` — 2.6 МБ — SHA256 `602ff7017a93311a…`
- `models--istupakov--gigaam-v3-onnx\snapshots\322c3b29492673eb7d0b434bfa9dfb8653e34d02\v3_rnnt_decoder.int8.onnx` — 0.8 МБ — SHA256 `b9ad90cf00a5619d…`
- `models--istupakov--gigaam-v3-onnx\snapshots\322c3b29492673eb7d0b434bfa9dfb8653e34d02\v3_rnnt_encoder.int8.onnx` — 214.2 МБ — SHA256 `fee39808a937beb4…`
- `models--istupakov--gigaam-v3-onnx\snapshots\322c3b29492673eb7d0b434bfa9dfb8653e34d02\v3_rnnt_joint.int8.onnx` — 0.3 МБ — SHA256 `343e49187edf9afc…`
- `models--istupakov--gigaam-v3-onnx\snapshots\322c3b29492673eb7d0b434bfa9dfb8653e34d02\v3_e2e_rnnt_vocab.txt` — 0.0 МБ — SHA256 `39abae20e6929982…`
- `models--istupakov--gigaam-v3-onnx\snapshots\322c3b29492673eb7d0b434bfa9dfb8653e34d02\v3_vocab.txt` — 0.0 МБ — SHA256 `a9143c30844d3c0b…`
- `models--istupakov--silero-vad-onnx\snapshots\b3e3ee3cce4c11ceb63b1a0b229d916069c1ddf6\silero_vad.onnx` — 2.2 МБ — SHA256 `1a153a22f4509e29…`
- `models--onnx-community--whisper-large-v3-turbo\snapshots\360ebcde2559d60bb474678be3c1de9ef347d01a\onnx\encoder_model.onnx` — 0.4 МБ — SHA256 `67241dccb6b4023e…`
- `models--t-tech--t-one\snapshots\106f3b0b32a9e107eb613312e4ebc61ff3d53926\model.onnx` — 137.5 МБ — SHA256 `707e4a282d503630…`
- `models--Wespeaker--wespeaker-voxceleb-campplus\snapshots\acf623ad8ca746e50baa432255cf8fc57c669c45\voxceleb_CAM++.onnx` — 27.9 МБ — SHA256 `b50810498b5bcf57…`

**Суммарный объём зафиксированных весов: 1.42 ГБ.**

## Лицензии и офлайн-политика

- **gigaam-v3-onnx** — MIT (веса ai-sage/GigaAM-v3, порт istupakov)
- **silero-vad-onnx** — MIT (snakers4/silero-vad)
- **whisper-large-v3-turbo** — MIT (веса OpenAI; порт onnx-community)
- **parakeet-tdt-0.6b-v3** — CC-BY-4.0 (NVIDIA) — атрибуция обязательна при дистрибуции
- **t-one** — Apache-2.0 (t-tech)
- **wespeaker-voxceleb-campplus** — Apache-2.0 (Wespeaker) — speaker-эмбеддинги для диаризации
- **onnx-asr / onnxruntime / numpy** — MIT
- **jiwer** — MIT
- **psutil** — BSD-3
- **scikit-learn** — BSD-3 (диаризация: k-means + silhouette)
- **ffmpeg (dev-сборка Windows)** — GPL-сборка gyan.dev — ТОЛЬКО для разработки; в .app поставлять LGPL-сборку

- Офлайн-политика: после однократной загрузки весов устанавливаются `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` (cli.py / adapter.load()); сетевых обращений при транскрибации нет.
- Все логи и job-JSON локальны (`jobs/<uuid>/`), удаляются вместе с каталогом задания; телеметрии и внешних отправок нет.
- Обновление весов = повторный bench на замороженном Eval (правило плана §5).
