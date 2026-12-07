<div align="center">
  <img src="assets/icon.webp" width="84" alt="Beeswax icon" />
  <h1>Beeswax</h1>
  <p>
    <strong>Keep only <em>your</em> voice on calls and recordings</strong><br />
    Offline virtual microphone for Windows — removes other people's voices, not just background noise.
  </p>
  <p>
    <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> ·
    <a href="https://github.com/ChickenPige0n/Beeswax/releases/latest">Download</a>
  </p>
  <img src="assets/screenshot.webp" width="820" alt="Beeswax UI" />
</div>

## Why would you need this?

Standard noise filters only separate speech from non-speech noise (like fans or typing) — so roommates, coworkers, and TV dialogue still come through. Beeswax learns **your** voice from a quick 6-second sample and extracts only you from the room mix.

| Sound in your room | Standard noise filter | Beeswax |
| :--- | :---: | :---: |
| Fans, typing, traffic | Removed | Removed |
| Roommates & nearby chatter | Leaks through | Removed |
| TV, videos & speaker dialogue | Leaks through | Removed |
| Your voice | Kept | Kept |

- **100% offline & private**: Your voice sample and mic audio never leave your PC.
- **Ready out of the box**: Unzip and run `beeswax.exe` — no extra setup or accounts.
- **Bilingual UI**: Switch between English and Simplified Chinese (`中文`) in one click.

## How It Works

<p align="center">
  <img src="assets/pipeline.webp" width="820" alt="How Beeswax isolates your voice from mixed room audio" />
</p>

## Quick Start

1. **Install [VB-CABLE](https://vb-audio.com/Cable/)** *(optional — skip if listening only on headphones)*.
2. **Download & launch**: Extract `beeswax-windows-x64.zip` from [Releases](https://github.com/ChickenPige0n/Beeswax/releases/latest) and open `beeswax.exe`.
3. **Record your voice**: In **Target Voice**, click **Record Voice** and speak alone for 6 seconds (Beeswax auto-keeps the clearest 3 seconds). Click **Play** to check it.
4. **Pick devices**: Set **Physical Mic** to your microphone and **Virtual Output** to **`CABLE Input (VB-Audio Virtual Cable)`** (or headphones). Use **Test Mic** to verify levels.
5. **Start filtering**: Click **Start Filtering**, then choose **`CABLE Output (VB-Audio Virtual Cable)`** as your microphone in Discord, Zoom, Teams, Tencent Meeting, OBS, or games.

## Troubleshooting

| Issue | Fix |
| --- | --- |
| Mic meter not moving (`0x80070005`) | Open **Settings → Mic Privacy ↗** and enable *Microphone access* and *Let desktop apps access your microphone*. |
| Echo or feedback | Use headphones when monitoring directly (never speakers), and turn off Windows *"Listen to this device"*. |
| Voice sounds over-processed | Re-record at normal call distance, and turn off Windows microphone *Audio Enhancements*. |

## Technical Details & Credits

- Architecture, optional NVIDIA CUDA setup, CLI flags, and building from source: **[AGENTS.md](AGENTS.md)**
- Performance benchmarks: **[docs/inference-performance.md](docs/inference-performance.md)**

Released under the [MIT License](LICENSE). Built with [gpui-fast](https://github.com/longbridge/gpui-fast) (Apache-2.0), [ort](https://github.com/pykeio/ort) & [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT), and [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) (Apache-2.0). [VB-CABLE](https://vb-audio.com/Cable/) is a separate product by VB-Audio.