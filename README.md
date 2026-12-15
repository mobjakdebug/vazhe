# Vazhe · واژه

An offline Persian dictionary for Windows. Say «دوش» to hear «دیشب», or say
«دیشب» to get the word back.

**[Download for Windows x64](https://github.com/mobjakdebug/vazhe/releases/latest)**

کلید Caps Lock را نگه دارید و واژه یا معنی آن را بگویید. با رها کردن کلید، پاسخ را می‌شنوید.

![Vazhe showing فضل as the answer to دانش](docs/vazhe.png)

## Getting started

Open `Vazhe-Standalone.exe`, or unzip `Vazhe-Windows-x64.zip` and run
`Vazhe.exe` inside the folder. The single file unpacks once per version.
Both builds include the recognition model and spoken answers for 124 words.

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
For new audio, use **Settings → Speech synthesis** to download the two voice
models (about 1.5 GB), then select **Pre-generate all speech**.

The Windows builds share settings and dictionary edits in `%LOCALAPPDATA%\Vazhe`.
Live recognition runs on this PC. On-demand recognition and the command-line
fallback save the last recording as `data\_utterance.wav` under that folder.

## Building on Windows

Use 64-bit Python 3.13 in a virtual environment. From a clean checkout:

```powershell
python -m pip install -r windows/requirements.txt
python -m unittest discover -s tests
python windows/prepare.py
python -m PyInstaller --noconfirm Vazhe.spec
```

`prepare.py` downloads and verifies the Q8 recognition model and both speech
engines. The build uses the dictionary and voice clips in `data/`. The two
Windows builds go in `dist/`. Run `windows\smoke.ps1` to test both with a
temporary profile.

Recognition uses [CrispASR](https://github.com/CrispStrobe/CrispASR) with
[SeyedAli's Persian Wav2Vec2 model](https://huggingface.co/SeyedAli/Persian-Speech-Transcription-Wav2Vec2-V1)
in [GGUF format](https://huggingface.co/officialmobai/Persian-meow).
The voices were generated with [Persian Chatterbox](https://huggingface.co/mazrba/Chatterbox-TTS-Persian-gguf).

## License

Vazhe is released under the custom **"Say My Name" License** — see
[LICENSE](LICENSE). Short version: say **mobjakdebug** before you copy it, keep
the name everywhere, and only say *under vazhe* if you want to re-attribute.
