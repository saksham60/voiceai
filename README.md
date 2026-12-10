# VoiceAI — Kokoro speech microservice

CPU-only INT8 ONNX speech synthesis, one FastAPI worker and one persistent model. No frontend, database or external inference API. Model assets are downloaded during Docker build. Free Render plan is experimental: 512 MB memory compliance and narration speed require actual inference verification.

Deploy using render.yaml as a Blueprint, or a Docker web service on Render free plan. Set TTS_API_KEY in the service environment (never commit it). Public GET /health indicates readiness. GET /v1/voices and POST /v1/audio/speech require Bearer authentication.

Example:

    curl -X POST "$TTS_URL/v1/audio/speech" -H "Authorization: Bearer $TTS_API_KEY" -H "Content-Type: application/json" -d '{"model":"kokoro","input":"Hello from VoiceAI","voice":"af_heart","speed":1.0,"response_format":"mp3"}' -o speech.mp3

Supported formats: WAV and MP3; 24 kHz mono; speed 0.5–2.0; English Kokoro voices; 4000 character input limit. Concurrent requests receive 429. Response headers report duration, synthesis time, startup time and memory.

Local Docker:

    docker build -t voiceai .
    docker run --rm --memory 512m --cpus 0.1 -p 10000:10000 -e TTS_API_KEY voiceai

The narration fixture is scripts/narration.txt. Actual model benchmark is not yet verified.
