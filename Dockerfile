FROM python:3.11-slim

WORKDIR /app

# Copy the entire source tree so api/main.py is at /app/api/main.py
COPY . ./

# Install only what the serve command needs at runtime.
# Skip faster-whisper; hosted link mode uses yt-dlp only for metadata.
# Gemini handles transcription without downloading audio on Render.
RUN pip install --no-cache-dir \
    "qdrant-client>=1.19.0" \
    "yt-dlp>=2026.1.26" \
    "groq>=1.6.0" \
    "python-dotenv>=1.2.3" \
    "typer>=0.21.0" \
    "rich>=14.4.0" \
    "fastapi>=0.141.1" \
    "uvicorn>=0.52.1" \
    "pydantic>=2.13.4" \
    "google-genai>=2.19.0" \
    "fastembed>=0.3.0" \
    "numpy<2"

# Provide a default PORT
ENV PORT=7860
EXPOSE $PORT

# Run uvicorn directly - bypasses ytrag serve's path check entirely.
# PYTHONPATH=/app makes both `ytrag` and `api` importable as top-level packages.
CMD ["sh", "-c", "PYTHONPATH=/app uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
