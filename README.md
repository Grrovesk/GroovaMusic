<h1 align="center">
  <img src="./assets/logo.png" width="52" align="absmiddle" alt="">
  GroovaMusic
</h1>

<p align="center">
  <strong>An End-to-End Music Generation&nbsp;Agent<br>
  Built Around a Stable Autoregressive&nbsp;Model with&nbsp;Continuous&nbsp;Representations</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/inclusionAI/GroovaMusic"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E" alt="Hugging Face model"></a>
  <a href="https://www.inclusion-ai.org/GroovaMusic/"><img src="https://img.shields.io/badge/Web%20Demo-Listen-2ea44f" alt="Web demo"></a>
</p>

## 🎧 Overview

<div align="justify">

GroovaMusic is an end-to-end music generation agent that transforms multimodal user requests (text, images, or both) into coherent, full-length songs. It comprises two components, Composer and Producer, which respectively translate user intent into structured musical conditions and synthesize high-fidelity audio from these conditions.

We release the inference code and pretrained weights for **Producer**, an autoregressive model that operates on continuous music representations to generate complete 48 kHz stereo songs from style prompts and structured lyrics.

</div>

[![GroovaMusic compared with other music generation systems on objective metrics (left) and subjective ratings (right)](./assets/groova.png)](./assets/groova.pdf)

## 🚀 Quick Start

### 📦 Installation

<div align="justify">

Use a CUDA-enabled NVIDIA GPU with PyTorch 2.9.1 and a matching FlashAttention 2
build. For faster inference, use `--backend sglang`.

</div>

```bash
pip install -r requirements.txt
```

<a id="producer-checkpoint"></a>

### 📥 Model Checkpoints

<div align="justify">

The Producer checkpoint will be available on Hugging Face. Set `MODEL_DIR`
to the parent directory of `groova/` and `msvae/`.

</div>

```text
checkpoint/
|-- groova/
|   |-- config.json
|   |-- model.safetensors
|   |-- tokenizer.json
|   `-- tokenizer_config.json
`-- msvae/
    |-- bigvgan_v2_48khz_25hz_base_vae64.json
    `-- model.safetensors
```

### 🎙️ Music Generation

<div align="justify">

Run the included [example](./examples/example.json) to generate a Mandarin
folk ballad. The command saves a single 48 kHz stereo WAV file at
`outputs/demo/song.wav`.

</div>

```bash
export MODEL_DIR=/path/to/checkpoint
python infer.py --model-dir "$MODEL_DIR" --output-dir outputs/demo
```

| Argument | Default | Description |
| --- | --- | --- |
| `--model-dir` | Required | Path to the checkpoint directory. |
| `--input` | `examples/example.json` | JSON file with `style_prompt` and `lyrics` strings. |
| `--output-dir` | `outputs` | Directory where the command writes `song.wav`. |
| `--backend` | `native` | Use native PyTorch or select SGLang with `--backend sglang`. |
| `--cot` | Off | Generate an internal ABC score before synthesizing audio. |
| `--streaming` | Off | Decode audio in chunks and append each chunk to the same WAV file. |

## 🏗️ Model Architecture

<div align="justify">

In the full GroovaMusic agent, Composer prepares the style prompt and
structured lyrics for Producer. With this release, you supply both directly.

</div>

![GroovaMusic workflow on the left and the Producer architecture on the right](./assets/architecture.png)

<div align="justify">

- **Stable autoregressive generation.** Producer generates one acoustic patch
  at a time. It encodes each new patch and feeds it back to the language model
  to guide the next step.
- **Continuous acoustic representations.** The flow matching head uses the
  language model state and recent acoustic patches to predict the next patch.
  The MSVAE decoder turns these continuous representations into stereo audio.
- **Optional symbolic planning.** With `--cot`, Producer first writes a score
  in ABC notation. The score guides generation alongside the style prompt and
  lyrics, giving the model a musical plan for the whole song.

</div>

## 🙏 Acknowledgements

<div align="justify">

We thank the teams behind [VoxCPM](https://github.com/OpenBMB/VoxCPM),
[Qwen2.5](https://github.com/QwenLM/Qwen3/tree/v2.5), and
[Transformers](https://github.com/huggingface/transformers).

</div>

## 📑 License

<div align="justify">

The [GroovaMusic Academic Research License](./LICENSE.txt) permits
**non-commercial academic research only**. Commercial use and production
deployment are prohibited. Part II of the license lists third-party components
and their respective terms.

</div>

<a id="technical-report"></a>

## 📚 Citation

<div align="justify">

If you use Producer in your research, please cite the GroovaMusic technical
report. The full citation will be available here when the report is published.

</div>

<!-- Replace the placeholders and uncomment the BibTeX entry before release.
```bibtex
@misc{groovamusic2026,
  title  = {GroovaMusic: An End-to-End Music Generation Agent Built Around a Stable Autoregressive Model with Continuous Representations},
  author = {REPLACE_WITH_AUTHORS},
  year   = {2026},
  url    = {REPLACE_WITH_REPORT_URL}
}
```
-->

## 📫 Contact

Share your tracks, compare prompts, and swap tips with other creators in our **GroovaMusic WeChat group**.

We welcome your questions, comments, and suggestions for improving GroovaMusic.

Scan the QR code below with WeChat to join.

<p align="center">
  <img src="./assets/wechat-group.png" width="360" alt="QR code to join the GroovaMusic WeChat group">
</p>
