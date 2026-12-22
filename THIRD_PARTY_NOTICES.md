# Third-party notices

## TinyASR

Vazhe bundles the Persian TinyASR model, Silero VAD model, and a native
`tinyasr-worker` process based on TinyASR at commit
`27a9038d667b49350b529dfcadb45c210f98be75`.

TinyASR's source, Persian model, and worker are distributed under the **GNU
General Public License, version 3 or later**. Their complete corresponding
source and the upstream license are included in the installed application
under `bundled/tinyasr-source/` and `bundled/tinyasr-worker-source/`. The
upstream project is available at <https://github.com/dkaraush/tinyasr>.

The TinyASR model and VAD asset are fetched from the pinned Hugging Face
revision recorded in `windows/prepare.py` and are verified by SHA-256 before
packaging.

## TinyASR training data attribution

The TinyASR authors identify YODAS v3 as a primary source used to train their
models. YODAS v3 was released by ESPnet under the Creative Commons Attribution
3.0 Unported license (CC BY 3.0), and the dataset card also identifies CC BY
4.0. The dataset card is at <https://huggingface.co/datasets/espnet/yodas3>;
the complete texts of both licenses are included under
`bundled/licenses/yodas/`. Attribute the dataset to William Chen, Shinnosuke
Takamichi, Sayaka Shiota, Satoru Fukayama, Samuele Cornell, and Shinji
Watanabe; see "YODAS v3: Over 1 Million Hours of High-Bandwidth, Stereophonic,
Multilingual Speech," Interspeech 2026,
<https://doi.org/10.21437/Interspeech.2026-386>. This notice credits the
upstream model's stated training source; it does not claim that Vazhe contains
or redistributes the YODAS dataset.

## CrispASR Persian fallback model

The offline CrispASR fallback is the Q4_K GGUF conversion of Seyed Ali's
Persian Wav2Vec2 model, based on the upstream
<https://huggingface.co/SeyedAli/Persian-Speech-Transcription-Wav2Vec2-V1>
model. Both the upstream model and its
<https://huggingface.co/officialmobai/Persian-meow> conversion repository
identify the MIT License. The GGUF is pinned and SHA-256 verified by
`windows/prepare.py`; it is included as `bundled/models/stt/persian-wav2vec2-v1-q4_k.gguf`.
The model author's dataset card identifies
<https://huggingface.co/datasets/SeyedAli/Persian-Audio-Dataset> as a training
data source. The included `bundled/licenses/persian-wav2vec2/LICENSE` contains
the MIT terms and credits the original model and GGUF conversion repositories.

## Silero VAD

The bundled `silero_vad.onnx` model is Silero VAD, distributed under the MIT
License. The copyright notice and complete license text are included at
`bundled/licenses/silero-vad/LICENSE`. Project: <https://github.com/snakers4/silero-vad>.
