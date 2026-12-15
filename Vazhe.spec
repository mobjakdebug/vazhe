# Build both Windows distributions from the same allowlist of local assets.
import hashlib
import json
import os
import struct
import subprocess
import sys
import zipfile
from base64 import urlsafe_b64encode
from pathlib import Path
from importlib.metadata import distribution
from PyInstaller import PACKAGEPATH, PLATFORM

root = Path(SPECPATH)
sys.path.insert(0, str(root))
import core
import numpy as np
import soundfile as sf
from PIL import Image
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

if sys.platform != 'win32' or sys.maxsize <= 2**32 or PLATFORM != 'Windows-64bit-intel':
    raise SystemExit('Build with Windows x64 Python.')


def require_x64(path):
    # A 64-bit interpreter does not guarantee that the EXE launcher is x64.
    with path.open('rb') as f:
        header = f.read(64)
        if len(header) == 64 and header[:2] == b'MZ':
            f.seek(struct.unpack_from('<I', header, 60)[0])
            if f.read(6) == b'PE\0\0\x64\x86':  # IMAGE_FILE_MACHINE_AMD64
                return
    raise SystemExit(f'Expected a Windows x64 executable: {path}')


def verify_launcher():
    # Check the actual windowed launcher against the installed wheel's RECORD.
    launcher = Path(PACKAGEPATH) / 'bootloader' / PLATFORM / 'runw.exe'
    dist = distribution('pyinstaller')
    record = next((p for p in dist.files or [] if dist.locate_file(p) == launcher), None)
    digest = urlsafe_b64encode(hashlib.sha256(launcher.read_bytes()).digest()).decode().rstrip('=')
    if not record or not record.hash or record.hash.mode != 'sha256' or record.hash.value != digest:
        raise SystemExit(f'PyInstaller launcher failed verification: {launcher}. Use a fresh x64 wheel.')
    require_x64(launcher)


verify_launcher()
generated = root / 'build' / 'package-assets'
generated.mkdir(exist_ok=True, parents=True)
logo = QSvgRenderer(str(root / 'assets/vazhe.svg'))
assert logo.isValid()
bitmap = QImage(1024, 1024, QImage.Format_RGBA8888)
bitmap.fill(0)
paint = QPainter(bitmap)
logo.render(paint)
paint.end()
ico = generated / 'Vazhe.ico'
Image.frombytes('RGBA', (1024, 1024), bytes(bitmap.bits())).save(
    ico, sizes=[(n, n) for n in (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)])

stt = root / 'persian-wav2vec2-v1-q8_0.gguf'
with stt.open('rb') as f:
    if hashlib.file_digest(f, 'sha256').hexdigest() != 'dcf2d32ebe651b75dcece2925d73524f4c044e9e2a1950f3ae6cb40f2b0d188e':
        raise ValueError('Expected the complete Persian-meow Q8 recognition model.')
defaults = dict(stt_model='models/stt/' + stt.name, stt_extra_args='-t 2 --no-flash-attn',
                max_record_seconds=6, hotkey='caps_lock', hotkey_mode='hold')
(generated / 'defaults.json').write_text(json.dumps(defaults), encoding='utf-8')
data = [(str(stt), 'bundled/models/stt'), (str(generated / 'defaults.json'), 'bundled'),
        (str(root / 'data/words.json'), 'bundled'), (str(root / 'README.md'), 'bundled'),
        (str(root / 'LICENSE'), 'bundled'),
        (str(root / 'assets/*.svg'), 'assets')]
for backend, directory in [('vulkan', root / 'bin/vulkan'), ('cpu', root / 'crispasr-windows-x86_64-cpu')]:
    engine = next(directory.rglob('crispasr.exe')).parent
    require_x64(engine / 'crispasr.exe')
    for item in [engine / 'crispasr.exe', engine / 'LICENSE', engine / 'THIRD_PARTY_NOTICES.txt', *engine.glob('*.dll')]:
        data.append((str(item), 'bundled/bin/' + backend))

# Only speech referenced by the dictionary belongs in a release. No microphone
# recordings, session logs, machine-specific settings, or synthesis weights.
store = core.WordStore()
voice = core.TtsEngine(core.Config(**defaults))
clips = {voice._cache_path(voice._prepared(m)) for m in store.speech_items(voice.cfg)}
if not clips:
    raise ValueError('No dictionary speech found.')
for clip in sorted(clips):
    if not clip.is_file() or sf.info(str(clip)).frames <= 0:
        raise ValueError(f'Pre-generate missing voice clip: {clip.name}')
    samples, rate = sf.read(str(clip), dtype='float32')
    if len(samples) < rate * .1 or not np.isfinite(samples).all() or np.max(np.abs(samples)) < .001:
        raise ValueError(f'Invalid voice clip: {clip.name}')
    data.append((str(clip), 'bundled/voices'))
print(f'Bundling {len(store)} words and {len(clips)} verified clips.', flush=True)

for pkg in ('numpy', 'pynput', 'soundfile', 'sounddevice', 'cffi', 'six', 'PySide6-Essentials', 'shiboken6'):
    dist = distribution(pkg)
    for entry in dist.files or []:
        if '.dist-info/' in str(entry) and entry.name.upper().startswith(('LICENSE', 'COPYING')):
            data.append((str(dist.locate_file(entry)), 'licenses/' + pkg + '/' + str(entry.parent)))

a = Analysis([str(root / 'app.py')], pathex=[str(root)], binaries=[], datas=data,
             hiddenimports=['pynput.keyboard._win32', 'pynput.mouse._win32', 'pynput._util.win32', '_cffi_backend'],
             excludes=['tkinter', 'IPython', 'matplotlib', 'scipy', 'pandas', 'pytest', 'PIL', 'notebook'])
# CrispASR runs out of its own directory; don't also ship identical copies
# of its dependencies in the root of the Python runtime.
engine_sources = {src for dest, src, _ in a.binaries if Path(dest).parts[:2] == ('bundled', 'bin')}
a.binaries = [(dest, src, typ) for dest, src, typ in a.binaries
              if src not in engine_sources or Path(dest).parent != Path('.')]
pyz = PYZ(a.pure)
options = dict(console=False, icon=str(ico), upx=False, strip=False)
desktop = EXE(pyz, a.scripts, [], exclude_binaries=True, name='Vazhe', **options)
folder = COLLECT(desktop, a.binaries, a.datas, name='Vazhe', upx=False, strip=False)
require_x64(Path(folder.name) / 'Vazhe.exe')

# The standard PyInstaller one-file loader re-extracts hundreds of MB on
# every run. Package the exact folder build for one extraction per version.
payload = generated / 'Vazhe.zip'
manifest = generated / 'manifest.txt'
desktop_dir = Path(folder.name)
with zipfile.ZipFile(payload, 'w') as archive, manifest.open('w', encoding='utf-8') as out:
    for path in sorted(desktop_dir.rglob('*')):
        if not path.is_file():
            continue
        name = path.relative_to(desktop_dir).as_posix()
        if path.suffix.lower() == '.exe':
            require_x64(path)
        with path.open('rb') as src:
            digest = hashlib.file_digest(src, 'sha256').hexdigest().upper()
        out.write(f'{digest} {name}\n')
        # The Q8 weights save only ~5% with deflate, but cost seconds to inflate.
        method = zipfile.ZIP_STORED if path.suffix == '.gguf' else zipfile.ZIP_DEFLATED
        archive.write(path, name, compress_type=method, compresslevel=4)
compiler = Path(os.environ['SystemRoot']) / 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
standalone = generated / 'Vazhe-Standalone.exe'
subprocess.run([str(compiler), '/nologo', '/target:winexe', '/platform:x64', '/optimize+',
                '/reference:System.IO.Compression.dll', '/reference:System.IO.Compression.FileSystem.dll',
                '/reference:System.Windows.Forms.dll', f'/win32icon:{ico}', f'/out:{standalone}',
                f'/resource:{manifest},manifest', f'/resource:{payload},files',
                str(root / 'windows/Standalone.cs')], check=True)
require_x64(standalone)
verify_launcher()
require_x64(desktop_dir / 'Vazhe.exe')
standalone.replace(desktop_dir.parent / standalone.name)
with (desktop_dir.parent / 'SHA256SUMS.txt').open('w', encoding='utf-8') as checksums:
    for path in (desktop_dir.parent / standalone.name, desktop_dir / 'Vazhe.exe'):
        with path.open('rb') as stream:
            sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        checksums.write(f'{sha}  {path.relative_to(desktop_dir.parent).as_posix()}\n')
        print(f'{path.name}: {sha}', flush=True)
