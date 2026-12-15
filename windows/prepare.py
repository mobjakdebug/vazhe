"""Fetch the three pinned inputs for a Windows release from a clean checkout."""
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import core


MODEL = 'persian-wav2vec2-v1-q8_0.gguf'
REVISION = '54502d86705d8491e1a0359e5059d6515fb9aacd'
MODEL_SHA = 'dcf2d32ebe651b75dcece2925d73524f4c044e9e2a1950f3ae6cb40f2b0d188e'
ENGINES = {
    'cpu': (9_998_643, 'e1e5ecb3e3bf11abedc8480a55238b98b39b2b9cf9cc60916dd550e4108a27dd'),
    'vulkan': (38_182_166, '08c555326f17cef477829241e02f81687072869ec77db4f99964fef4daf93392'),
}


def prepare():
    core._download(f'https://huggingface.co/{core.STT_REPO}/resolve/{REVISION}/{MODEL}',
                   ROOT / MODEL, print, expected_size=373_303_584, expected_sha256=MODEL_SHA)
    for backend, (size, digest) in ENGINES.items():
        name = f'crispasr-windows-x86_64-{backend}'
        archive = core._download(f'{core.CRISPASR_RELEASES}/download/v0.8.59/{name}.zip',
                                 ROOT / 'build' / f'{name}.zip', print,
                                 expected_size=size, expected_sha256=digest)
        destination = ROOT / ('bin/vulkan' if backend == 'vulkan' else name)
        with zipfile.ZipFile(archive) as z:
            z.extractall(destination)


if __name__ == '__main__':
    prepare()
