<div align="center">

# YouTube Scrapper - Timestamped Video Transcripts & Q&A

**Ask questions about public YouTube videos and playlists with Gemini timestamped transcripts, Qdrant retrieval, and cited player seek links**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-Transcription-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Index-DC244C?style=for-the-badge&logoColor=white)
![Render](https://img.shields.io/badge/Render-Web%20App-46E3B7?style=for-the-badge&logo=render&logoColor=white)

</div>

---

![YouTube Scrapper System Architecture](Youtube-Scrapper.jpg)

> **Live Deployments:**
> * **Interactive Web App:** [youtubescrapper-mb60.onrender.com](https://youtubescrapper-mb60.onrender.com/)

## Verified scope and validation

- **Functional / data scope:** Supports public single-video and playlist imports with timestamped transcript citations. [Evaluation fixtures](eval/golden.json) contain **4 refusal-check entries**, plus two retrieval templates excluded by the runner.
- **Automated validation:** 38 pytest tests passed ([GitHub Actions run, 2026-12-18](https://github.com/Shashank17singh/Youtube-Scrapper/actions/runs/50376192253), commit `d990dfb`). No measured statement or branch coverage percentage was verified.
- **Measurement limits:** The transcript corpus varies with imports. No completed ground-truth retrieval benchmark or verified transcription accuracy/latency result is recorded; citation timestamps may be approximate.

## Using the app

1. Import a public video or playlist from the Search box or the dedicated import form. The hosted app does not require an access code.
2. Wait for the transcript to finish, then ask a question about the imported videos. Select a video to browse its transcript.
3. Click a transcript line or an answer citation to seek to that moment. Gemini-generated timestamps are approximate.

If the host cannot read a single video's duration, enter its exact duration under **Import options**. The defaults are **10 videos per playlist** and **60 minutes per video**. Imports can take several minutes, especially for long lectures. Videos that cannot be processed are reported separately.

## How it works

| Mode | Import and search |
| --- | --- |
| **Public video and playlist imports** | FastAPI validates YouTube URLs. yt-dlp, or the optional YouTube Data API, looks up metadata. Gemini transcribes each public video in bounded time windows. Answers are generated from the selected cached transcripts with timestamp citations. |
| **Built-in lecture collection** | An optional pre-indexed collection uses faster-whisper, a configured embedding model, and Qdrant for retrieval. It is separate from public imports, which do not write to the Qdrant index. |

The frontend uses native JavaScript and the YouTube IFrame Player API. Transcripts for public imports are held in memory; restarting the service or evicting a transcript can require re-importing.

## Run locally

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Shashank17singh/Youtube-Scrapper.git
cd Youtube-Scrapper
uv sync
```

Create a local `.env` from [the example](.env.example). For link imports, set:

```ini
YTRAG_ENABLE_LINK_MODE=1
GEMINI_API_KEY=replace_with_your_server_key
```

Start the server:

```bash
uv run uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. The built-in collection has a separate setup documented in [SETUP.md](SETUP.md).

## Server configuration

| Setting | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Server credential for transcription and link-mode Q&A. Do not commit it or expose it to the browser. |
| `YTRAG_LINK_ACCESS_CODE` | Optional. Leave it unset to allow public imports and automatically begin importing on paste. Set it to restrict imports on your deployment. |
| `YOUTUBE_DATA_API_KEY` | Optional YouTube Data API v3 credential for metadata when the hosting provider cannot retrieve it with yt-dlp. |
| `YTRAG_LINK_MAX_VIDEOS`, `YTRAG_LINK_MAX_SECONDS` | Import limits for playlist size and video duration. |

Public imports are rate-limited, but they still use the server's Gemini quota. Source captions are not downloaded by Gemini. Results depend on audio quality, Google API availability, and whether the video owner allows embedded playback.

## Tests

```bash
uv run --with pytest pytest tests/ -q
uvx ruff check .
```

[MIT License](LICENSE)
