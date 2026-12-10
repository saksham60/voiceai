"""Download public model assets at build time; no inference-time network."""
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

BASE = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'
FILES = {'kokoro-v1.0.int8.onnx': 50_000_000, 'voices-v1.0.bin': 1_000_000}

def main():
    directory = Path(os.getenv('MODEL_DIR', 'models'))
    directory.mkdir(parents=True, exist_ok=True)
    for name, minimum in FILES.items():
        path = directory / name
        if not path.exists() or path.stat().st_size < minimum:
            tmp = path.with_suffix(path.suffix + '.part')
            try:
                request = urllib.request.Request(BASE + name, headers={'User-Agent': 'kokoro-speech-build/1.0'})
                with urllib.request.urlopen(request, timeout=120) as response, tmp.open('wb') as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
                if tmp.stat().st_size < minimum:
                    raise RuntimeError(f'Unexpected asset size: {name}')
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        with path.open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        expected = os.getenv('MODEL_SHA256' if name.endswith('.onnx') else 'VOICES_SHA256')
        if expected and digest.lower() != expected.lower():
            raise RuntimeError(f'Checksum mismatch: {name}')
        print(f'{name}: {path.stat().st_size} bytes sha256={digest}', flush=True)

if __name__ == '__main__':
    main()
