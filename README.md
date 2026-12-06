# YouTube Scrapper

Retrieval-Augmented Generation over YouTube playlists providing natural-language answers and citations that jump directly to exact video timestamps.

---

## Overview

YouTube Scrapper is an educational video search engine and conversational assistant. It ingests video playlists, extracts audio streams via `yt-dlp`, runs batched transcription with `faster-whisper` (CTranslate2), and builds semantic vector embeddings using multilingual `BAAI/bge-m3` models stored in Qdrant.

When students ask questions in English or Hinglish, the query engine retrieves the most relevant video segments and generates answers. Each citation includes interactive timestamp links that call `player.seekTo()` on an embedded YouTube player, jumping directly to the exact second in the lecture where the concept was taught.

---

## Architecture Overview

```mermaid
graph TD
    subgraph Ingestion_Pipeline [Ingestion Pipeline]
    A[YouTube Playlist] -->|yt-dlp| B(Audio Extraction)
    B -->|faster-whisper| C(Transcription & Timestamps)
    C -->|Time-Window Logic| D(Chunking)
    D -->|BAAI/bge-m3| E(Embeddings Generation)
    E -->|Upsert| F[(Qdrant Vector Database)]
    end

    subgraph Query_Engine [Query Engine]
    G[User Query] -->|BAAI/bge-m3| H(Query Embedding)
    H -->|Vector Search| F
    F -->|Top-K Chunks| I(LLM Generation)
    G --> I
    I -->|Answers + Timestamps| J[FastAPI Backend]
    end

    subgraph User_Interface [User Interface]
    J --> K[Interactive Web UI]
    K -->|iframe API| L[YouTube Player Jump]
    end

    classDef io fill:#f9f0ff,stroke:#8a2be2,stroke-width:2px,color:#000;
    classDef core fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#000;
    classDef logic fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#000;

    class A,K,L io;
    class B,C,D,E,F core;
    class G,H,I,J logic;
```

---

## Features

| Feature | Description |
| ------- | ----------- |
| **Interactive Timestamp Seeking** | Citations bind directly to the embedded YouTube iframe API (`seekTo()`) to jump without leaving the page |
| **High-Throughput Transcription** | CTranslate2-accelerated `faster-whisper` with batched inference transcribing 68+ hours of lecture video in ~8 hours |
| **Multilingual Hinglish Retrieval** | `BAAI/bge-m3` dense embeddings delivering high semantic retrieval accuracy across mixed English and Hindi queries |
| **Idempotent Ingestion Pipeline** | Automatic resume markers and cached transcript states survive network interruptions without reprocessing |
| **Bundled Transcripts** | Pre-computed JSON transcripts (~1.4 KB per minute of video) are committed to allow local indexing in seconds |
| **Stateless Serving Architecture** | Cloud-managed Qdrant indices and lightweight FastAPI web services requiring zero persistent local disk |

---

## Technology Stack

| Component | Technologies |
| :-------- | :----------- |
| **Audio Extraction** | `yt-dlp`, `PyAV` |
| **Speech-to-Text** | `faster-whisper` (CTranslate2) |
| **Embeddings** | `sentence-transformers`, `BAAI/bge-m3` |
| **Vector Database** | `Qdrant Cloud` |
| **LLM Inference** | `Groq` API |
| **CLI & Tools** | `typer`, `rich`, `uv` |
| **API & Serving** | `FastAPI`, `uvicorn` |
| **Frontend** | Vanilla HTML5 / JavaScript, YouTube IFrame Player API |
| **Testing & Quality** | `pytest`, `ruff` |

---

## Project Structure

```
Youtube-Scrapper/
├── api/
│   ├── static/               # HTML5 frontend with embedded YouTube player
│   └── main.py               # FastAPI backend service
├── eval/
│   └── golden.json           # Retrieval evaluation golden benchmark set
├── transcripts/              # Pre-computed transcription JSON files
├── ytrag/
│   ├── answer.py             # LLM response generation and prompt templates
│   ├── chunk.py              # Time-window chunking algorithms
│   ├── cli.py                # Typer CLI administration suite
│   ├── config.py             # Settings and environment loader
│   ├── embed.py              # SentenceTransformer model wrapper
│   ├── evaluate.py           # Evaluation scoring harness
│   ├── index.py              # Qdrant upsert and hybrid vector search
│   ├── playlist.py           # yt-dlp metadata and audio downloader
│   └── transcribe.py         # faster-whisper inference runner
├── tests/
│   ├── test_chunking.py      # Unit tests for time-window splitting
│   └── test_rate_limit.py    # API rate limiter tests
├── Dockerfile                # Production container definition
├── pyproject.toml            # Project dependencies and packaging
└── README.md
```

---

## Setup and Installation

### Prerequisites

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) package manager
- A [Groq API key](https://console.groq.com/keys)
- A [Qdrant Cloud account](https://cloud.qdrant.io/) (free cluster)

### 1. Clone the repository

```bash
git clone https://github.com/Shashank17singh/Youtube-Scrapper.git
cd Youtube-Scrapper
uv sync
```

*(Optional for CUDA GPU acceleration)*:

```bash
uv sync --extra cuda
```

### 2. Configure environment variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_key
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_key
YTRAG_LLM_BACKEND=groq
YTRAG_ROOT=.
```

### 3. Build index and launch application

Build the search index from pre-computed transcripts:

```bash
uv run ytrag reindex
```

Start the web application:

```bash
uv run ytrag serve
```

Navigate to `http://localhost:8000` in your browser.

---

## Running the Tests

Execute automated tests:

```bash
uv run pytest tests/
```

Run static code analysis and linting:

```bash
uv run ruff check .
```

---

## Deployment

The application is containerized and deployable to container platforms (such as Render or Railway):

```bash
docker build -t youtube-scrapper .
docker run -p 8000:8000 --env-file .env youtube-scrapper
```

---

## Operational Considerations & Limitations

- **Acoustic Clarity & Dialect Handling**: Automated speech-to-text accuracy across mixed conversational Hinglish depends on audio recording quality and microphone clarity.
- **Video Embedding Permissions**: In-browser synchronized playback relies on the YouTube IFrame API and respects third-party embedding permissions configured by content owners.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Ask about a link you provide

Set `GEMINI_API_KEY` on the server and enable `YTRAG_ENABLE_LINK_MODE=1`, then
restart the FastAPI app. Open **Use your own YouTube video or playlist** and
paste a public video URL or the playlist's `/playlist?list=...` URL. Click a
transcript line or an answer citation to seek in the embedded player. The
built-in playlist still uses its original index. No key is sent to the browser.
When `YTRAG_LINK_ACCESS_CODE` is unset, pasting a valid YouTube URL in either
input starts import automatically. Anyone who can access a public deployment
can then spend its Gemini quota. Set `YTRAG_LINK_ACCESS_CODE` or add external
authentication to limit access. The Gemini credential remains server-side.

The playlist listing uses yt-dlp for metadata only, or the YouTube Data API if
`YOUTUBE_DATA_API_KEY` is configured. This separate key is useful when YouTube
blocks metadata lookups from a hosting provider. Gemini receives the public
video URL and generates transcripts, not the creator's captions. Timestamps are
approximate. Imports default to at most 10 videos and 60 minutes per video,
configurable through `.env.example`. A watch URL with both video and playlist
IDs imports only that video. Failed or unavailable videos are reported and
skipped. Transcript caching is in memory, so imports may need to be repeated on
restart or eviction; run a single server worker for link mode. Link answers use
only the selected cached transcripts, with keyword-based excerpt selection for
larger sets. There is no shared Qdrant write for imported content.

If a hosting provider cannot retrieve video metadata, enter the exact duration
for a single public video under **Import options**. The app uses it only as a
fallback, still sends the public link to Gemini, and enforces the configured
duration limit. Playlist discovery requires working yt-dlp listing in the
hosting environment or a separate YouTube Data API v3 key.
