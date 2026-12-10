"""CPU-only Kokoro engine. Heavy dependencies are loaded once at startup."""
import io
import logging
import os
import re
import threading
import wave
from pathlib import Path
from time import perf_counter

from .metrics import memory_metrics

log = logging.getLogger('uvicorn.error')

import numpy as np

SAMPLE_RATE = 24000
MAX_AUDIO_SECONDS = 600

def split_phonemes(text: str, limit: int):
    """Bound graph input, preferring punctuation then whitespace; never drop tokens."""
    remaining = ' '.join(text.split())
    while remaining:
        if len(remaining) <= limit:
            yield remaining
            return
        window = remaining[:limit]
        cuts = [m.end() for m in re.finditer(r'[.!?;,:](?:\s|$)', window)]
        cut = next((c for c in reversed(cuts) if c >= limit // 3), 0)
        if not cut:
            cut = window.rfind(' ')
        if cut <= 0:
            cut = limit
        piece = remaining[:cut].strip()
        if piece:
            yield piece
        remaining = remaining[cut:].lstrip()

def pcm16(audio):
    samples = np.asarray(audio, dtype=np.float32).ravel()
    if not np.isfinite(samples).all():
        raise RuntimeError('Model returned non-finite audio')
    return (np.clip(samples, -1.0, 1.0) * 32767).astype('<i2').tobytes()

def encode_chunks(chunks, fmt):
    """Encode as chunks arrive; no full float32 narration is retained."""
    out = io.BytesIO()
    count = 0
    if fmt == 'wav':
        writer = wave.open(out, 'wb')
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(SAMPLE_RATE)
    else:
        import lameenc
        writer = lameenc.Encoder()
        writer.set_bit_rate(64)
        writer.set_in_sample_rate(SAMPLE_RATE)
        writer.set_channels(1)
        writer.set_quality(5)
    try:
        for audio in chunks:
            data = pcm16(audio)
            count += len(data) // 2
            if count > SAMPLE_RATE * MAX_AUDIO_SECONDS:
                raise ValueError('Generated audio exceeds the duration limit')
            if fmt == 'wav':
                writer.writeframesraw(data)
            else:
                out.write(writer.encode(data))
        if count == 0:
            raise ValueError('No speakable audio generated')
        if fmt == 'mp3':
            out.write(writer.flush())
    finally:
        if fmt == 'wav':
            writer.close()
    return out.getvalue(), count / SAMPLE_RATE

class KokoroEngine:
    def __init__(self):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        start = perf_counter()
        directory = Path(os.getenv('MODEL_DIR', 'models'))
        model = directory / 'kokoro-v1.0.int8.onnx'
        voices = directory / 'voices-v1.0.bin'
        self.chunk_limit = int(os.getenv('MAX_PHONEMES', '100'))
        if not 16 <= self.chunk_limit <= 200:
            raise ValueError('MAX_PHONEMES must be 16–200')
        limit_mib = memory_metrics()['cgroup_limit_mib']
        if limit_mib is not None and limit_mib <= 512:
            self.chunk_limit = min(self.chunk_limit, 24)
        log.info('Kokoro effective chunk limit=%d phonemes; cgroup limit=%s MiB', self.chunk_limit, limit_mib)
        threads = int(os.getenv('ORT_THREADS', '1'))
        if not 1 <= threads <= 4:
            raise ValueError('ORT_THREADS must be 1–4')
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        opts.add_session_config_entry('session.inter_op.allow_spinning', '0')
        opts.add_session_config_entry('session.disable_prepacking', os.getenv('ORT_DISABLE_PREPACK', '1'))
        self.session = ort.InferenceSession(str(model), sess_options=opts,
                                            providers=['CPUExecutionProvider'])
        self.kokoro = Kokoro.from_session(self.session, str(voices))
        speed_input = next(i for i in self.session.get_inputs() if i.name == 'speed')
        if speed_input.type not in ('tensor(float)', 'tensor(double)', 'tensor(float16)'):
            raise RuntimeError('Expected a model with fractional speed support')
        self.voices = sorted(v for v in self.kokoro.get_voices() if v.startswith(('af_', 'am_', 'bf_', 'bm_')))
        if not self.voices:
            raise RuntimeError('No English voice profiles found')
        self._lock = threading.Lock()
        self.load_seconds = perf_counter() - start

    def chunks(self, text, voice, speed):
        lang = 'en-gb' if voice.startswith(('bf_', 'bm_')) else 'en-us'
        phonemes = self.kokoro.tokenizer.phonemize(text, lang)
        style = self.kokoro.get_voice_style(voice)
        pieces = iter(split_phonemes(phonemes, self.chunk_limit))
        current = next(pieces, None)
        if current is None:
            raise ValueError('Input contains no speakable phonemes')
        for following in pieces:
            log.info('Synthesizing chunk with %d phonemes', len(current))
            audio, sr = self.kokoro.create(current, voice=style, speed=speed,
                                          lang=lang, is_phonemes=True, trim=True,
                                          sentence_pause=0, clause_pause=0)
            if sr != SAMPLE_RATE:
                raise RuntimeError('Unexpected sample rate')
            yield audio
            pause = 0.22 if current[-1] in '.!?' else 0.09 if current[-1] in ',;:' else 0.035
            yield np.zeros(int(SAMPLE_RATE * pause / speed), dtype=np.float32)
            current = following
        log.info('Synthesizing final chunk with %d phonemes', len(current))
        audio, sr = self.kokoro.create(current, voice=style, speed=speed,
                                      lang=lang, is_phonemes=True, trim=True,
                                      sentence_pause=0, clause_pause=0)
        if sr != SAMPLE_RATE:
            raise RuntimeError('Unexpected sample rate')
        yield audio

    def synthesize(self, text, voice, speed, fmt):
        with self._lock:
            return encode_chunks(self.chunks(text, voice, speed), fmt)
