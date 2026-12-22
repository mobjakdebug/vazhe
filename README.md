# Vazhe · واژه

An offline Persian dictionary for Windows. Say «دوش» to hear «دیشب», or say
«دیشب» to get the word back.

**[Download for Windows x64](https://github.com/mobjakdebug/vazhe/releases/latest)**

کلید Caps Lock را نگه دارید و واژه یا معنی آن را بگویید. با رها کردن کلید، پاسخ را می‌شنوید.

![Vazhe showing فضل as the answer to دانش](docs/vazhe.png)

## Getting started

Open `Vazhe-Standalone.exe`, or unzip `Vazhe-Windows-x64.zip` and run
`Vazhe.exe` inside the folder. The single file unpacks once per version.
Both builds include TinyASR and premade spoken answers for 124 words.

Wait for **Live ready**. Hold **Caps Lock** while speaking and release it to
hear the answer. You can also click the microphone to start and stop.
Click a recent match to replay it.

If a word is also a synonym, the word wins. For example, «مدهوش» is both a
dictionary entry and a clue for «بی‌خویشتن». Choose **Settings → Matching →
Synonym to word** to practice just the reverse direction.

## Adding words

تو هر لاین یک کلمه اضافه کنید

```text
غوک : قورباغه
اهلیّت : شایستگی، لیاقت
```

You can say either «شایستگی» or «لیاقت». New entries work as text immediately.
Premade audio is included for the release dictionary. New speech can be
generated with the developer-side CrispASR tools, but is not required by users.

The Windows builds share settings and dictionary edits in `%LOCALAPPDATA%\Vazhe`.
Live recognition runs locally on this PC with TinyASR.

## Building on Windows

Use 64-bit Python 3.13 in a virtual environment. From a clean checkout:

```powershell
python -m pip install -r windows/requirements.txt
python -m unittest discover -s tests
python windows/prepare.py
cargo build --release --locked --manifest-path windows/tinyasr-worker/Cargo.toml
python -m PyInstaller --noconfirm Vazhe.spec
```

`prepare.py` downloads and verifies the Persian TinyASR model and Silero VAD.
The build uses the dictionary and voice clips in `data/`. The two Windows
builds go in `dist/`.
Run `windows\smoke.ps1` to test both with a temporary profile.

Recognition uses only [TinyASR](https://github.com/dkaraush/tinyasr) with its
Persian `fa.tzf` model and bundled Silero VAD. User releases contain no
CrispASR executables or old Persian STT GGUF models. CrispASR remains available
on the developer machine for generating premade voices. TinyASR's source and
GPL-3.0-or-later license, the worker's corresponding source, and third-party
notices are included in the Windows builds under `bundled/`. The notices cover
the TinyASR model's stated YODAS v3 training-data attribution and the Silero
VAD MIT license.
The voices were generated with [Persian Chatterbox](https://huggingface.co/mazrba/Chatterbox-TTS-Persian-gguf).

## License

Vazhe is released under the custom **"Say My Name" License** — see
[LICENSE](LICENSE). Short version: say **mobjakdebug** before you copy it, keep
the name everywhere, and only say *under vazhe* if you want to re-attribute.
