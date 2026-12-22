"""Fetch the verified release inputs from a clean checkout."""
import gzip
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import core


ENGINES = {
    'cpu': (9_998_643, 'e1e5ecb3e3bf11abedc8480a55238b98b39b2b9cf9cc60916dd550e4108a27dd'),
    'vulkan': (38_182_166, '08c555326f17cef477829241e02f81687072869ec77db4f99964fef4daf93392'),
}
TINYASR_REPO = 'TelegramMessenger/TinyASR'
TINYASR_REVISION = '444b8ff30da9237f4b0e9532bf483d158dde40cb'
CRISP_MODEL_REPO = 'officialmobai/Persian-meow'
CRISP_MODEL_REVISION = '54502d86705d8491e1a0359e5059d6515fb9aacd'
CRISP_MODEL_FILE = 'persian-wav2vec2-v1-q4_k.gguf'
CRISP_MODEL_SIZE = 222_046_496
CRISP_MODEL_SHA256 = 'f5ff18f58645ff9c617684aceab5732b406228fb624614b33bf527b82f1e7c64'
TINYASR_FILES = {
    'fa.tzf': ('models/fa.tzf.gz', 35_815_690,
               '88dce8f9af55e337f325834222808017fe5764a35e5a8ac52375b4779808e71f'),
    'silero_vad.onnx': ('models/silero_vad.onnx.gz', 1_936_861,
                        '4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13'),
}


def decompress_verified(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.part')
    with gzip.open(source, 'rb') as src, temporary.open('wb') as dst:
        while chunk := src.read(1 << 20):
            dst.write(chunk)
    if temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f'Empty decompressed TinyASR asset: {source.name}')
    temporary.replace(destination)
    print(f'Decompressed {destination.name}', flush=True)


def prepare():
    for backend, (size, digest) in ENGINES.items():
        name = f'crispasr-windows-x86_64-{backend}'
        archive = core._download(f'{core.CRISPASR_RELEASES}/download/v0.8.59/{name}.zip',
                                 ROOT / 'build' / f'{name}.zip', print,
                                 expected_size=size, expected_sha256=digest)
        destination = ROOT / ('bin/vulkan' if backend == 'vulkan' else name)
        with zipfile.ZipFile(archive) as z:
            z.extractall(destination)
    tiny_dir = ROOT / 'models' / 'stt'
    for name, (remote, size, digest) in TINYASR_FILES.items():
        compressed = core._download(
            f'https://huggingface.co/{TINYASR_REPO}/resolve/{TINYASR_REVISION}/{remote}',
            ROOT / 'build' / 'tinyasr' / Path(remote).name, print,
            expected_size=size, expected_sha256=digest)
        target = tiny_dir / name
        decompress_verified(compressed, target)
    model = core._download(
        f'https://huggingface.co/{CRISP_MODEL_REPO}/resolve/{CRISP_MODEL_REVISION}/{CRISP_MODEL_FILE}',
        tiny_dir / CRISP_MODEL_FILE, print,
        expected_size=CRISP_MODEL_SIZE, expected_sha256=CRISP_MODEL_SHA256)
    print(f'Verified CrispASR fallback model: {model.name}', flush=True)


if __name__ == '__main__':
    prepare()
