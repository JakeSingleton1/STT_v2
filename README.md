# STT v2.0 — Local Speech-to-Text Transcription Suite

> **100 % offline · no cloud · no telemetry · law-enforcement grade data privacy**

---

## Overview

STT v2.0 is a lightweight, fully local audio transcription application powered by
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (a CTranslate2-optimised
build of OpenAI Whisper). All processing happens on-device; no audio, transcription
data, or metadata ever leaves the machine.

**Key capabilities**

| Feature | Detail |
|---|---|
| Transcription engine | faster-whisper (tiny / base / small / medium / large-v3) |
| Supported input formats | WAV, MP3, MP4, M4A, FLAC, OGG, OPUS |
| Live microphone recording | Built-in capture with real-time waveform |
| Export formats | TXT, SRT (subtitles), JSON (with word timestamps) |
| Languages | 99 + languages + Auto-detect |
| GPU acceleration | CUDA (NVIDIA) · CPU (all platforms including Apple Silicon) |
| GUI framework | CustomTkinter — dark, modern, touch-friendly |

---

## System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| Python | 3.9 | 3.11 + |
| RAM | 4 GB | 8 GB + |
| Storage (models) | 150 MB (base) | 3 GB (large-v3) |
| OS | macOS 12 · Windows 10 · Ubuntu 20.04 | |
| ffmpeg | required (any version) | latest stable |

---

## Installation

### 1 · Install ffmpeg (system dependency)

**macOS**
```bash
brew install ffmpeg
```

**Ubuntu / Debian**
```bash
sudo apt update && sudo apt install ffmpeg -y
```

**Windows**
Download from <https://ffmpeg.org/download.html>, extract, and add the `bin/` folder
to your system `PATH`.

---

### 2 · Create a Python virtual environment

```bash
cd "STT_v2.0"

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

---

### 3 · Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Apple Silicon note:** CTranslate2 ships pre-built wheels for arm64. CPU int8
> inference on M-series chips is already highly optimised — no extra steps needed.

> **NVIDIA GPU note:** Replace `ctranslate2` with `ctranslate2-cuda` and set
> *Device → CUDA* and *Compute Type → float16* in the app Settings panel.

---

### 4 · Launch the application

```bash
python main.py
```

On first run, the app will prompt you to select a Whisper model. The model weights
are downloaded once to `~/.cache/huggingface/hub/` and reused on subsequent launches.

---

## First-Run Walkthrough

1. **Select a model** in the Settings panel (⚙). `base` is a good starting point — fast
   and accurate for English. Use `small` or `medium` for multilingual or noisy audio.
2. **Load audio** — click *Browse File* or drag-and-drop a file onto the drop zone.
   — or —
   Click *Record* to capture live microphone input.
3. **Configure options** — choose Language (or leave Auto), select Task
   (*Transcribe* or *Translate to English*), and toggle timestamps.
4. **Click Transcribe ⚡** — progress is shown in the status bar.
5. **Review & edit** the output in the text panel (fully editable).
6. **Export** using the buttons at the bottom:
   - `Export TXT` — plain text, optionally with time-stamps
   - `Export SRT` — subtitle file compatible with VLC, ffmpeg, etc.
   - `Export JSON` — full segment + word-level timestamps

---

## Model Reference

| Model | Size | English WER | Speed (CPU) | Use case |
|---|---|---|---|---|
| tiny | 39 MB | ~10 % | Very fast | Real-time draft |
| base | 74 MB | ~7 % | Fast | General use |
| small | 244 MB | ~4 % | Moderate | Quality/speed balance |
| medium | 769 MB | ~3 % | Slow | High accuracy |
| large-v3 | 1.5 GB | ~2 % | Very slow | Maximum accuracy |

---

## Project Structure

```
STT_v2.0/
├── main.py                     # Entry point
├── requirements.txt
├── README.md
├── app/
│   ├── core/
│   │   ├── transcriber.py      # faster-whisper engine wrapper
│   │   ├── audio_handler.py    # Microphone recording (sounddevice)
│   │   └── file_manager.py     # Audio loading & export helpers
│   ├── gui/
│   │   ├── main_window.py      # Root CTk window + layout
│   │   ├── transcription_panel.py  # Main workspace panel
│   │   ├── settings_panel.py   # Model / device / output settings
│   │   ├── history_panel.py    # Session history browser
│   │   └── components/
│   │       ├── waveform.py     # Matplotlib waveform canvas
│   │       └── sidebar.py      # Navigation sidebar
│   └── utils/
│       ├── config.py           # Persistent config (JSON)
│       └── themes.py           # Colour palette & CTk theme
├── assets/icons/               # UI icons (PNG/SVG)
└── exports/                    # Default transcription output folder
```

---

## Privacy & Security Notice

- All audio processing is performed **locally** using on-device model weights.
- No network connection is required after initial model download.
- Model weights are stored in `~/.cache/huggingface/hub/` (standard HuggingFace cache).
- Exported transcriptions are written only to the directory you specify.
- No logs, crash reports, or usage data are sent anywhere.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'sounddevice'` | `pip install sounddevice` and verify PortAudio is installed |
| Microphone not detected | Check OS microphone permissions for your terminal / app |
| `ffmpeg not found` | Ensure ffmpeg is on your `PATH` (`ffmpeg -version`) |
| Model download fails | Check internet connectivity; models are cached after first download |
| Slow transcription | Use a smaller model (`base`/`tiny`) or enable CUDA if available |
| `CUDA out of memory` | Switch to CPU or use `int8` compute type in Settings |

---

## License

For internal law-enforcement use only. Redistribution prohibited without written
authorization. Whisper model weights are subject to the
[MIT License](https://github.com/openai/whisper/blob/main/LICENSE) from OpenAI.
# STT_v2
