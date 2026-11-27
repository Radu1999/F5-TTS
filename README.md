# F5-TTS-RO: Extending F5-TTS to Romanian TTS via Lightweight Input Adaptation

[![Paper (ConsILR-2025)](https://img.shields.io/badge/ConsILR--2025-10.47743%2FConsILR2025.04-blue)](https://doi.org/10.47743/ConsILR2025.04)
[![arXiv](https://img.shields.io/badge/arXiv-2512.12297-b31b1b.svg)](https://arxiv.org/abs/2512.12297)
[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-Citation-4285F4)](https://scholar.google.com/citations?view_op=view_citation&hl=ro&user=PsVJEdcAAAAJ&citation_for_view=PsVJEdcAAAAJ:qjMakFHDy7sC)
[![Audio Samples](https://img.shields.io/badge/Audio-Samples-orange)](https://github.com/racai-ro/Ro-F5TTS)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

Official implementation of **F5-TTS-RO: Extending F5-TTS to Romanian TTS via Lightweight Input Adaptation**
by Radu-Gabriel Chivereanu and Tiberiu Boroș (Research Institute for Artificial Intelligence
"Mihai Drăgănescu", Romanian Academy — RACAI), published at
[ConsILR-2025](https://conferences.info.uaic.ro/consilr/2025/proceedings-2025.html)
([PDF](https://conferences.info.uaic.ro/consilr/2025/papers/RChivereanu.pdf),
[arXiv:2512.12297](https://arxiv.org/abs/2512.12297),
[Google Scholar](https://scholar.google.com/citations?view_op=view_citation&hl=ro&user=PsVJEdcAAAAJ&citation_for_view=PsVJEdcAAAAJ:qjMakFHDy7sC)).

This codebase starts from [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS) and extends it
non-invasively with a lightweight, trainable input-level adapter for Romanian speech
synthesis and Romanian–English code-switching, keeping all original pretrained F5-TTS
weights frozen. Audio samples are available at
[racai-ro/Ro-F5TTS](https://github.com/racai-ro/Ro-F5TTS).

> For upstream F5-TTS documentation, English/Chinese usage, and deployment runtimes, refer
> to [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS).

## Method

Instead of fine-tuning the full TTS backbone (which degrades zero-shot voice cloning on
small single-language corpora), F5-TTS-RO keeps the pretrained F5-TTS model frozen and
trains only a lightweight input-level adapter on the text side:

```
ŷ = TTS( ConvNeXt( E_R(x) ) )
```

- `E_R(x)` — a trainable character-level embedding matrix initialized from the frozen base
  F5-TTS character embeddings.
- `ConvNeXt(·)` — a stack of 4 ConvNeXt-V2 blocks (dim 512) modeling character
  co-dependencies as a "soft" letter-to-sound layer mapping Romanian orthography into the
  frozen backbone's embedding space.

### Romanian–English Code-Switching

Wrap English spans in `~...~` to switch between the Romanian adapter and the frozen base
embedding within the same utterance:

- **Romanian spans (default, outside `~...~`)** pass through the trainable `LanguageModule`.
- **English spans (inside `~...~`)** bypass the Romanian adapter and use the frozen F5-TTS
  character embeddings directly.
- Both streams are merged positionally before entering the frozen text encoder.

### Paper Results (Common Voice 22.0 Romanian, 1,000 samples)

| System | WER (↓) | MER (↓) | WIL (↓) | WIP (↑) | Speaker Sim. (TitaNet-L, ↑) |
|---|---:|---:|---:|---:|---:|
| MMS-TTS-RON | 5.77% | 5.63% | 9.52% | 90.48% | — |
| **F5-TTS-RO (adapter)** | **5.27%** | **5.15%** | **8.23%** | **91.77%** | **0.9013 ± 0.0319** |
| F5-TTS (full fine-tune) | 3.62% | 3.52% | 5.39% | 96.92% | 0.7946 ± 0.0578 |

### Extensions on top of F5-TTS

The upstream `DiT` backbone and `Trainer` are left untouched; the Romanian adaptation is
isolated into:

- `src/f5_tts/model/backbones/ro_dit.py` — `LanguageModule` and `RoDiT(DiT)` backbone
  (checkpoint keys `transformer.language_module.*`) with `~` code-switching.
- `src/f5_tts/model/language_trainer.py` — `LanguageAdapterTrainer(Trainer)` subclass for
  frozen-backbone adapter training, in-place embedding initialization, and lightweight
  adapter-only `.safetensors` exports.
- `src/f5_tts/configs/ROTTS_v1_Base.yaml` (and `ROTTS_Small.yaml`) — model configs
  selecting `backbone: RoDiT`.
- `run_training.sh`, `src/f5_tts/infer/infer_cli.py`, and `src/f5_tts/infer/infer_gradio.py`
  — CLI, Gradio UI, and training entrypoints wired for `ROTTS_v1_Base` / `Ro-F5TTS`.

## Installation

```bash
conda create -n f5-tts-ro python=3.10
conda activate f5-tts-ro

# Install PyTorch matching your CUDA / device setup, e.g.:
pip install torch==2.4.0+cu124 torchaudio==2.4.0+cu124 --extra-index-url https://download.pytorch.org/whl/cu124

# Editable install
pip install -e .
```

## Inference

### Command Line (`f5-tts_infer-cli`)

#### 1. Default Romanian checkpoint

Uses `ckpts/ro_tts_lang_mod/model_last.pt` (or automatically overlays
`ckpts/ro_tts_lang_mod/adapter_last.safetensors` onto the base F5-TTS weights if only the
adapter file is present) and `data/ro_tts_pinyin/vocab.txt`:

```bash
f5-tts_infer-cli \
    --model ROTTS_v1_Base \
    --no_ema \
    --ref_audio "reference.wav" \
    --ref_text "Transcrierea audio de referință." \
    --gen_text "Bună ziua! Acesta este un test cu ~code switching~ în engleză." \
    --output_dir outputs \
    --output_file out.wav
```

- `--no_ema` loads `model_state_dict` directly (recommended for Ro-F5TTS checkpoints; omit
  it to load `ema_model_state_dict` instead).
- Plain Romanian text requires no special tokens; wrap English spans in `~...~` for
  code-switching.
- Pass `--ref_text ""` to transcribe `--ref_audio` automatically with Whisper.

#### 2. Custom or legacy checkpoint

```bash
f5-tts_infer-cli \
    --model ROTTS_v1_Base \
    --ckpt_file path/to/checkpoint.pt \
    --vocab_file data/ro_tts_pinyin/vocab.txt \
    --no_ema \
    --ref_audio "reference.wav" \
    --ref_text "Transcrierea audio de referință." \
    --gen_text "Text de sintetizat în limba română."
```

- Unexpected keys from older experimental checkpoints are ignored with a warning, while
  missing required weights still fail loudly.

#### 3. Adapter-only checkpoint

Overlay a lightweight `adapter_*.safetensors` file (local path or `hf://...`) directly
onto the pretrained `SWivid/F5-TTS` base weights:

```bash
f5-tts_infer-cli \
    --model ROTTS_v1_Base \
    --adapter_ckpt ckpts/ro_tts_lang_mod/adapter_last.safetensors \
    --ref_audio "reference.wav" \
    --ref_text "Transcrierea audio de referință." \
    --gen_text "Bună ziua!"
```

### Python API

```python
from f5_tts.api import F5TTS

tts = F5TTS(
    model="ROTTS_v1_Base",
    ckpt_file="ckpts/ro_tts_lang_mod/model_last.pt",  # or adapter_last.safetensors
    vocab_file="data/ro_tts_pinyin/vocab.txt",
    use_ema=False,
)
wav, sr, spec = tts.infer(
    ref_file="reference.wav",
    ref_text="Transcrierea audio de referință.",
    gen_text="Bună ziua! Test de ~code switching~.",
    file_wave="out.wav",
)
```

### Gradio Web UI

```bash
f5-tts_infer-gradio --port 7860
```

Select **Ro-F5TTS** to synthesize Romanian (and `~...~` code-switched text), or use
**Custom** to load any local or `hf://` full or adapter-only checkpoint.

## Training

The paper trains the adapter on the Romanian **SWARA** corpus (~21 h, 17 speakers),
prepared under `data/ro_tts_pinyin/` using `src/f5_tts/train/datasets/prepare_csv_wavs.py`
(`pinyin` tokenizer, which preserves Romanian diacritics unchanged) and its `vocab.txt`.

Paper hyperparameters (Table 1):

| Hyperparameter | Value |
|---|---|
| Learning rate | `1e-4` |
| Batch size | `16384` audio frames (`max_samples = 128`) |
| Warmup updates | `50` |
| Total updates | `40500` |
| Hardware | 1× NVIDIA A100 (~12 h) |

Launch training with `run_training.sh` (authenticate with `wandb login` / `WANDB_API_KEY`,
or pass `--logger None` to disable W&B):

```bash
./run_training.sh
```

`run_training.sh` runs `finetune_cli.py --exp_name ROTTS_v1_Base --finetune ...`, which
automatically fetches the frozen pretrained `F5TTS_v1_Base` backbone from Hugging Face
(override with `--pretrain <path>`), trains only `transformer.language_module`, and writes
both full resumable checkpoints (`ckpts/ro_tts_lang_mod/model_last.pt`) and lightweight
adapter-only weights (`ckpts/ro_tts_lang_mod/adapter_last.safetensors`).

## Citation

If you use this code or method in your research, please cite our paper:

```bibtex
@inproceedings{chivereanu-boros-2025-f5tts-ro,
  title     = {{F5-TTS-Ro}: Extending {F5-TTS} to {Romanian} {TTS} via Lightweight Input Adaptation},
  author    = {Chivereanu, Radu-Gabriel and Boro{\c{s}}, Tiberiu},
  booktitle = {Proceedings of the 20th International Conference on Linguistic Resources and Tools for Natural Language Processing (ConsILR-2025)},
  year      = {2025},
  address   = {Bucharest, Romania},
  doi       = {10.47743/ConsILR2025.04},
  url       = {https://doi.org/10.47743/ConsILR2025.04}
}
```

Preprint version:

```bibtex
@misc{chivereanu2025f5ttsro,
  title         = {{F5-TTS-RO}: Extending {F5-TTS} to {Romanian} {TTS} via Lightweight Input Adaptation},
  author        = {Chivereanu, Radu-Gabriel and Boro{\c{s}}, Tiberiu},
  year          = {2025},
  eprint        = {2512.12297},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2512.12297}
}
```

Please also cite the base **F5-TTS** model that this repository builds upon:

```bibtex
@inproceedings{chen-etal-2025-f5,
  title     = {{F5-TTS}: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching},
  author    = {Chen, Yushen and Niu, Zhikang and Ma, Ziyang and Deng, Keqi and Wang, Chunhui and Zhao, Jian and Yu, Kai and Chen, Xie},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2025},
  pages     = {6255--6271},
  address   = {Vienna, Austria},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2025.acl-long.313}
}
```

## License & Attribution

- **Code ([`LICENSE`](LICENSE))**: Released under the **MIT License**. This repository is
  derived from [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS) (Copyright © 2024 Yushen
  CHEN, MIT License), whose original copyright and permission notices are preserved in
  [`LICENSE`](LICENSE). F5-TTS-RO extensions are Copyright © 2025 Radu-Gabriel Chivereanu
  and Tiberiu Boroș.
- **Pretrained F5-TTS Base Weights**: The pretrained `SWivid/F5-TTS` checkpoints are
  licensed under **CC-BY-NC** (non-commercial) due to their Emilia training dataset. Full
  checkpoints (`model_*.pt`) contain the frozen base weights and are therefore subject to
  the same CC-BY-NC terms; adapter-only weights (`adapter_*.safetensors`) do not
  redistribute the base weights, though inference still requires the CC-BY-NC base model.
- **Datasets**: The SWARA Speech Corpus (Stan et al., 2017) and Mozilla Common Voice 22.0
  (Ardila et al., 2020) are not redistributed here and remain governed by their respective
  licenses.
