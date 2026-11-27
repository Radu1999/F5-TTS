# Ro-F5TTS: Romanian TTS via Lightweight Input Adaptation

**F5-TTS-RO: Extending F5-TTS to Romanian TTS via Lightweight Input Adaptation**
(Radu-Gabriel Chivereanu, Tiberiu Boros) —
[arXiv:2512.12297](https://arxiv.org/abs/2512.12297), accepted at LREC-COLING 2026.

This repository is a clean extension of [F5-TTS](https://github.com/SWivid/F5-TTS) implementing
the paper's method: a **frozen F5-TTS backbone + a lightweight input-level adapter** (`RoDiT`)
that extends the text encoder to Romanian while leaving the base `DiT` / `F5TTS_v1_Base` /
`E2TTS_Base` models and English/Chinese capabilities completely intact. Example audio:
[github.com/racai-ro/Ro-F5TTS](https://github.com/racai-ro/Ro-F5TTS).

## Method & Architecture

Instead of finetuning the whole model, Ro-F5TTS appends a small sub-network on the text
input side and trains only that, keeping all original F5-TTS weights frozen:

```
ŷ = TTS( ConvNeXt( E_R(x) ) )
```

- `E_R(x)` — a trainable character-level embedding matrix for the Romanian vocabulary,
  initialized in-place from the frozen F5-TTS embedding (`RoDiT.init_adapter_embeddings`).
- `ConvNeXt(·)` — a stack of 4 ConvNeXt-V2 blocks (dim 512) modeling character
  co-dependencies as a "soft" letter-to-sound layer.

Implementation layout (upstream `DiT` and `Trainer` stay untouched):

- `src/f5_tts/model/backbones/ro_dit.py` — `LanguageModule` and `RoDiT(DiT)` (checkpoint
  keys `transformer.language_module.text_embed.*` and `transformer.language_module.text_blocks.*`).
- `src/f5_tts/model/language_trainer.py` — `LanguageAdapterTrainer(Trainer)` subclass handling
  non-strict base backbone loading, in-place adapter embedding init, and lightweight
  adapter-only `.safetensors` exports alongside full resumable `.pt` checkpoints.
- `src/f5_tts/configs/ROTTS_v1_Base.yaml` / `ROTTS_Small.yaml` — Hydra model configs
  selecting `backbone: RoDiT`.

### Code switching

In mixed Romanian–English text, `~` toggles between Romanian (default, region `0`) and
English (inside `~...~`, region `1`). `RoDiT` strips `~` markers while tracking a
cumulative region flag per token: Romanian spans use `LanguageModule` (English spans
receive a placeholder id inside the adapter), and English spans use the frozen F5-TTS
character embedding (`TextEmbedding.text_embed`). The combined sequence then passes
through the frozen ConvNeXt text encoder. Code switching is enabled only on `RoDiT`, so
literal `~` characters in base `F5TTS_v1_Base` / `E2TTS_Base` prompts remain untouched.

## Training

Data: Romanian audio + transcripts (SWARA corpus in the paper), prepared under
`data/ro_tts_pinyin/` with `src/f5_tts/train/datasets/prepare_csv_wavs.py` (`pinyin`
tokenizer; Romanian diacritics pass through unchanged) and its `vocab.txt`.

Paper setup (Table 1):

| parameter | value |
|---|---|
| learning rate | 1e-4 |
| batch size | 16384 frames (≤ 128 samples) |
| warmup updates | 50 |
| total updates | 40500 |
| hardware | 1× A100, ~12 h |

`run_training.sh` wraps the exact command:

```bash
# Authenticate with W&B (either `wandb login` or `export WANDB_API_KEY=<key>`),
# or pass `--logger None` to disable W&B logging.
./run_training.sh
```

which runs:

```bash
accelerate launch src/f5_tts/train/finetune_cli.py --exp_name ROTTS_v1_Base --finetune \
    --logger wandb --dataset_name ro_tts --num_warmup_updates 50 --last_per_updates 2000 \
    --log_samples --learning_rate 1e-4 --save_per_updates 300 \
    --batch_size_per_gpu 16384 --max_samples 128 --keep_last_n_checkpoints 3 \
    --epochs 50 --checkpoint_path ro_tts_lang_mod
```

Checkpoints are written to `ckpts/ro_tts_lang_mod/`:
- `model_last.pt` + rotated `model_<update>.pt` — full resumable checkpoints (EMA weights loaded automatically at inference).
- `adapter_last.safetensors` + rotated `adapter_<update>.safetensors` — lightweight adapter-only weights (`transformer.language_module.*` only) that can be overlaid on top of the official Hugging Face `SWivid/F5-TTS` base model.

With `--finetune`, `finetune_cli.py` automatically fetches
`SWivid/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors` from Hugging Face (or copies a
local file passed via `--pretrain <path>`) into `ckpts/ro_tts_lang_mod/` as `pretrained_*`.
Passing `--exp_name F5TTS_v1_Base` / `F5TTS_Base` / `E2TTS_Base` preserves standard upstream
full finetuning.

## Inference (Romanian & Code-Switching)

### CLI

#### 1. Default local Romanian checkpoint

Uses `ckpts/ro_tts_lang_mod/model_last.pt` (or automatically overlays
`ckpts/ro_tts_lang_mod/adapter_last.safetensors` onto the official base model if only the
adapter file is present) and `data/ro_tts_pinyin/vocab.txt` (falling back to
`data/Emilia_ZH_EN_pinyin/vocab.txt`):

```bash
f5-tts_infer-cli \
    --model ROTTS_v1_Base \
    --ref_audio "reference.wav" \
    --ref_text "Transcrierea audio de referință." \
    --gen_text "Bună ziua! Acesta este un test cu ~code switching~ în engleză." \
    --output_dir outputs \
    --output_file out.wav
```

- Wrap English spans in `~...~` to trigger code-switching; plain Romanian text needs no markers.
- Pass `--ref_text ""` to transcribe `--ref_audio` automatically with Whisper.

#### 2. Custom or legacy checkpoint

To load a specific `.pt` / `.safetensors` checkpoint (including older checkpoints that
still contain removed experimental keys, which are safely ignored with a warning):

```bash
f5-tts_infer-cli \
    --model ROTTS_v1_Base \
    --ckpt_file path/to/checkpoint.pt \
    --vocab_file data/ro_tts_pinyin/vocab.txt \
    --ref_audio "reference.wav" \
    --ref_text "Transcrierea audio de referință." \
    --gen_text "Text de sintetizat în limba română."
```

Add `--no_ema` to load `model_state_dict` instead of `ema_model_state_dict` (useful for
legacy or early-stage checkpoints).

#### 3. Adapter-only checkpoint

Overlay a lightweight `adapter_*.safetensors` file (local path or `hf://...`) onto the
official Hugging Face `SWivid/F5-TTS` base weights:

```bash
f5-tts_infer-cli \
    --model ROTTS_v1_Base \
    --adapter_ckpt ckpts/ro_tts_lang_mod/adapter_last.safetensors \
    --ref_audio "reference.wav" \
    --ref_text "Transcrierea audio de referință." \
    --gen_text "Bună ziua!"
```

#### 4. Base English/Chinese models

Upstream base models remain available unchanged:

```bash
f5-tts_infer-cli --model F5TTS_v1_Base --ref_audio ref_en.wav --ref_text "..." --gen_text "..."
f5-tts_infer-cli --model E2TTS_Base    --ref_audio ref_en.wav --ref_text "..." --gen_text "..."
```

### Python API

```python
from f5_tts.api import F5TTS

tts = F5TTS(
    model="ROTTS_v1_Base",
    ckpt_file="ckpts/ro_tts_lang_mod/model_last.pt",  # or adapter_last.safetensors
    vocab_file="data/ro_tts_pinyin/vocab.txt",
)
wav, sr, spec = tts.infer(
    ref_file="reference.wav",
    ref_text="Transcrierea audio de referință.",
    gen_text="Bună ziua! Test de ~code switching~.",
    file_wave="out.wav",
)
```

### Gradio web UI

```bash
f5-tts_infer-gradio --port 7860
```

Select **Ro-F5TTS** in the model selector to synthesize Romanian (with optional `~...~`
English spans). **F5-TTS_v1** (base EN/ZH), **E2-TTS**, and **Custom** (accepts local or
`hf://` full and adapter-only checkpoints, auto-detecting `RoDiT`) are available in the
same UI. When a local checkpoint exists under `ckpts/ro_tts_lang_mod/`, **Ro-F5TTS** is
selected by default; otherwise the UI starts with **F5-TTS_v1**.

## Finetuning with / without the base ConvNeXt text encoder

The base `DiT` text encoder (`TextEmbedding`) uses a learned embedding plus an optional
stack of `conv_layers` ConvNeXt-V2 blocks (default `4` in all shipped configs; `0` for
embedding only). Note that `LanguageModule` has its own 4 ConvNeXt-V2 blocks controlled
separately via `adapter_conv_layers`.

- **With ConvNeXt (default)**: all shipped configs use `conv_layers: 4`.
- **Without ConvNeXt**: set `conv_layers: 0` (either in `ROTTS_v1_Base.yaml` / `++model.arch.conv_layers=0` or in `finetune_cli.py`), and pass matching `conv_layers: 0` at inference time.

## Evaluation

`src/f5_tts/train/compare.py` generates mel-spectrogram and flow-trajectory comparisons
between the base pretrained `DiT` and the adapted `RoDiT` model on the same prompt.

## Installation

```bash
# Python 3.10 environment
conda create -n f5-tts python=3.10
conda activate f5-tts

# PyTorch for your device, e.g.
pip install torch==2.4.0+cu124 torchaudio==2.4.0+cu124 --extra-index-url https://download.pytorch.org/whl/cu124

# install (editable, since training is part of the repo)
pip install -e .
```

## Citation

If you use Ro-F5TTS, please cite:

```bibtex
@inproceedings{chivereanu-boros-2026-f5ts-ro,
  title     = {F5-TTS-RO: Extending F5-TTS to Romanian TTS via Lightweight Input Adaptation},
  author    = {Chivereanu, Radu-Gabriel and Boros, Tiberiu},
  booktitle = {Proceedings of LREC-COLING 2026},
  year      = {2026}
}
```

and the base model:

```bibtex
@article{chen-etal-2024-f5tts,
      title={F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching},
      author={Yushen Chen and Zhikang Niu and Ziyang Ma and Keqi Deng and Chunhui Wang and Jian Zhao and Kai Yu and Xie Chen},
      journal={arXiv preprint arXiv:2410.06885},
      year={2024},
}
```

## License

Code is released under MIT License. The pre-trained F5-TTS models are licensed under the
CC-BY-NC license due to the training data Emilia, which is an in-the-wild dataset.
