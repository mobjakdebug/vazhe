"""Fetch the verified release inputs from a clean checkout."""
import gzip
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import core


TINYASR_REPO = 'TelegramMessenger/TinyASR'
TINYASR_REVISION = '444b8ff30da9237f4b0e9532bf483d158dde40cb'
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
    tiny_dir = ROOT / 'models' / 'stt'
    for name, (remote, size, digest) in TINYASR_FILES.items():
        compressed = core._download(
            f'https://huggingface.co/{TINYASR_REPO}/resolve/{TINYASR_REVISION}/{remote}',
            ROOT / 'build' / 'tinyasr' / Path(remote).name, print,
            expected_size=size, expected_sha256=digest)
        target = tiny_dir / name
        decompress_verified(compressed, target)


if __name__ == '__main__':
    prepare()
