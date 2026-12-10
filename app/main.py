import asyncio
import hmac
import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Literal

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, ValidationError, field_validator
from starlette.requests import ClientDisconnect

from .metrics import memory_metrics

log = logging.getLogger('uvicorn.error')
MAX_BODY_BYTES = 32 * 1024
ALIASES = {'alloy': 'af_heart', 'echo': 'am_adam', 'fable': 'bf_emma',
           'onyx': 'am_michael', 'nova': 'af_nova', 'shimmer': 'af_bella'}
MODELS = ('kokoro', 'kokoro-82m', 'tts-1', 'tts-1-hd')

class SpeechRequest(BaseModel):
    model: Literal['kokoro', 'kokoro-82m', 'tts-1', 'tts-1-hd'] = 'kokoro'
    input: str = Field(min_length=1, max_length=4000)
    voice: str = Field(default='af_heart', min_length=1, max_length=64)
    speed: float = Field(default=1.0, ge=0.5, le=2.0, allow_inf_nan=False)
    response_format: Literal['wav', 'mp3'] = 'mp3'

    @field_validator('input')
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError('Input cannot be blank')
        return value.strip()

def default_engine():
    from .engine import KokoroEngine
    return KokoroEngine()

def create_app(engine_factory=default_engine, api_key=None):
    @asynccontextmanager
    async def lifespan(app):
        key = api_key if api_key is not None else os.getenv('TTS_API_KEY', '')
        if not key or not key.strip():
            raise RuntimeError('TTS_API_KEY must be set')
        app.state.key = key.encode('utf-8')
        start = perf_counter()
        app.state.engine = await anyio.to_thread.run_sync(engine_factory)
        app.state.startup_seconds = perf_counter() - start
        app.state.lock = asyncio.Lock()
        log.info('Kokoro loaded in %.3fs; memory=%s', app.state.startup_seconds, memory_metrics())
        try:
            yield
        finally:
            app.state.engine = None

    app = FastAPI(title='Kokoro Speech', version='1.0.0', lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)

    def auth(request):
        scheme, _, token = request.headers.get('authorization', '').partition(' ')
        if scheme.lower() != 'bearer' or not hmac.compare_digest(token.encode('utf-8'), request.app.state.key):
            raise HTTPException(401, 'Invalid or missing API key', headers={'WWW-Authenticate': 'Bearer'})

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        kind = 'authentication_error' if exc.status_code == 401 else 'server_error' if exc.status_code >= 500 else 'rate_limit_error' if exc.status_code == 429 else 'invalid_request_error'
        return JSONResponse({'error': {'message': exc.detail, 'type': kind}}, status_code=exc.status_code, headers=exc.headers)

    @app.get('/health')
    async def health():
        ready = getattr(app.state, 'engine', None) is not None
        return JSONResponse({'status': 'ok' if ready else 'not_ready'}, status_code=200 if ready else 503)

    @app.get('/v1/voices')
    async def voices(request: Request):
        auth(request)
        available = app.state.engine.voices
        return {'object': 'list', 'data': [
            {'id': v, 'object': 'voice', 'language': 'en-GB' if v.startswith(('bf_', 'bm_')) else 'en-US'}
            for v in available], 'aliases': {k: v for k, v in ALIASES.items() if v in available},
            'speed_range': [0.5, 2.0]}

    @app.post('/v1/audio/speech')
    async def speech(request: Request):
        auth(request)
        lock = app.state.lock
        if lock.locked():
            raise HTTPException(429, 'Speech engine busy; retry shortly', headers={'Retry-After': '5'})
        async with lock:
            if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json':
                raise HTTPException(415, 'Content-Type must be application/json')
            length = request.headers.get('content-length')
            if length is not None:
                try:
                    size = int(length)
                except ValueError:
                    raise HTTPException(400, 'Invalid Content-Length')
                if size < 0 or size > MAX_BODY_BYTES:
                    raise HTTPException(413, 'Request body too large')
            body = bytearray()
            try:
                with anyio.fail_after(15):
                    async for chunk in request.stream():
                        if len(body) + len(chunk) > MAX_BODY_BYTES:
                            raise HTTPException(413, 'Request body too large')
                        body.extend(chunk)
            except TimeoutError:
                raise HTTPException(408, 'Request body timed out')
            except ClientDisconnect:
                raise HTTPException(400, 'Client disconnected')
            try:
                payload = SpeechRequest.model_validate_json(bytes(body))
            except ValidationError as exc:
                fields = ', '.join('.'.join(map(str, e['loc'])) or 'body' for e in exc.errors(include_input=False, include_context=False))
                raise HTTPException(400, f'Invalid speech request: {fields}')
            engine = app.state.engine
            voice = ALIASES.get(payload.voice, payload.voice)
            if voice not in engine.voices:
                raise HTTPException(400, 'Unknown voice; see /v1/voices')
            start = perf_counter()
            try:
                audio, duration = await anyio.to_thread.run_sync(engine.synthesize, payload.input, voice, payload.speed, payload.response_format)
            except ValueError as exc:
                log.warning('Speech input could not be synthesized: %s', type(exc).__name__)
                raise HTTPException(400, 'Input could not be synthesized or exceeds audio limits')
            except Exception:
                log.exception('Speech synthesis failed')
                raise HTTPException(500, 'Speech synthesis failed')
            elapsed = perf_counter() - start
            metrics = memory_metrics()
            headers = {'X-Audio-Duration-Seconds': f'{duration:.4f}', 'X-Synthesis-Seconds': f'{elapsed:.4f}',
                       'X-Startup-Seconds': f'{app.state.startup_seconds:.4f}', 'Cache-Control': 'no-store'}
            for name, value in metrics.items():
                if value is not None:
                    headers['X-' + name.replace('_', '-')] = f'{value:.2f}'
            log.info('Speech format=%s voice=%s audio=%.2fs synthesis=%.2fs memory=%s', payload.response_format, voice, duration, elapsed, metrics)
            return Response(audio, media_type='audio/wav' if payload.response_format == 'wav' else 'audio/mpeg', headers=headers)
    return app

app = create_app()
