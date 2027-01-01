"""Gradio interface for GroovaMusic."""

import argparse
import json
import os
import shutil
import sys
import tempfile
import wave
from pathlib import Path
from contextlib import closing

import gradio as gr
from huggingface_hub import snapshot_download
import torch

from groova import GroovaMusic, Msvae


os.environ.setdefault("GROOVA_DISABLE_TORCH_COMPILE", "1")
torch._dynamo.config.suppress_errors = True


MODEL = None
MODEL_DIR = None
MODEL_BACKEND = None
DEFAULT_REPO_ID = "inclusionAI/GroovaMusic"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "checkpoints" / "GroovaMusic"
MIN_CHECKPOINT_FREE_GIB = 13.5


def cuda_status():
    if not torch.cuda.is_available():
        return "No CUDA GPU detected", None
    device_name = torch.cuda.get_device_name(0)
    return f"CUDA GPU: {device_name}", device_name


def require_cuda():
    available, device_name = cuda_status()
    if not torch.cuda.is_available():
        raise gr.Error(
            "GroovaMusic requires a CUDA NVIDIA GPU. "
            "No CUDA GPU was detected. In WSL, verify that NVIDIA WSL GPU "
            "support is enabled and that you are using a CUDA-enabled PyTorch "
            "build; CPU-only torch installations are not supported."
        )
    return available


def load_example():
    example_path = Path(__file__).resolve().parent / "examples" / "example.json"
    if example_path.exists():
        prompt = json.loads(example_path.read_text(encoding="utf-8"))
        if isinstance(prompt, dict):
            return prompt.get("style_prompt", ""), prompt.get("lyrics", "")
    return "", ""


def find_model_dir_from_args():
    for index, argument in enumerate(sys.argv):
        if argument == "--model-dir" and index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return os.environ.get("MODEL_DIR", str(DEFAULT_MODEL_DIR))


def resolve_model_dir(model_dir, repo_id, progress=None):
    model_dir = model_dir.strip() if model_dir else str(DEFAULT_MODEL_DIR)
    root = Path(model_dir).expanduser()
    root = root.resolve()
    root.parent.mkdir(parents=True, exist_ok=True)

    def required_files(checkpoint_root):
        groova_dir = checkpoint_root / "groova"
        msvae_dir = checkpoint_root / "msvae"
        return (
            groova_dir / "config.json",
            groova_dir / "model.safetensors",
            groova_dir / "tokenizer.json",
            groova_dir / "tokenizer_config.json",
            msvae_dir / "bigvgan_v2_48khz_25hz_base_vae64.json",
            msvae_dir / "model.safetensors",
        )

    groova_dir = root / "groova"
    msvae_dir = root / "msvae"
    required = required_files(root)
    if groova_dir.is_dir() and msvae_dir.is_dir() and all(path.is_file() for path in required):
        return root

    repo_id = repo_id.strip() or DEFAULT_REPO_ID
    free_gib = shutil.disk_usage(root.parent).free / (1024**3)
    if free_gib < MIN_CHECKPOINT_FREE_GIB:
        raise gr.Error(
            f"Not enough disk space for the GroovaMusic checkpoint: "
            f"{free_gib:.2f} GiB free, at least "
            f"{MIN_CHECKPOINT_FREE_GIB:.1f} GiB required. "
            f"Choose another checkpoint directory with --model-dir or the "
            f"Model checkpoint directory field."
        )

    if progress is not None:
        progress(0.05, desc=f"Downloading {repo_id}...")

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    last_error = None
    snapshot = None

    for attempt in range(2):
        try:
            if progress is not None and attempt:
                progress(0.05, desc="Retrying download with resumable HTTP...")
            snapshot = snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                local_dir=str(root),
                max_workers=1,
            )
            break
        except Exception as exc:
            last_error = exc

    if snapshot is None:
        detail = str(last_error).strip()
        raise gr.Error(
            f"Could not download checkpoint {repo_id}. "
            f"Last download error: {detail or 'unknown network error'}"
        ) from last_error

    root = Path(snapshot).resolve()
    if not all(path.is_file() for path in required_files(root)):
        raise gr.Error(
            f"Downloaded checkpoint is incomplete: {root}. "
            "Expected groova/ and msvae/ model directories."
        )
    if progress is not None:
        progress(0.2, desc="Checkpoint downloaded.")
    return root


def generate_music(
    model_dir,
    repo_id,
    backend,
    style_prompt,
    lyrics,
    cot,
    duration_seconds,
    inference_timesteps,
    progress=gr.Progress(),
):
    global MODEL, MODEL_DIR, MODEL_BACKEND

    require_cuda()
    root = resolve_model_dir(model_dir, repo_id, progress)
    progress(0.25, desc="Loading GroovaMusic...")

    if MODEL is None or MODEL_DIR != str(root.resolve()) or MODEL_BACKEND != backend:
        MODEL = GroovaMusic(root, backend=backend)
        MODEL_DIR = str(root.resolve())
        MODEL_BACKEND = backend

    style_prompt = style_prompt.strip()
    lyrics = lyrics.strip()
    if not style_prompt:
        raise gr.Error("Enter a style prompt.")
    if not lyrics:
        raise gr.Error("Enter lyrics.")

    temp_dir = Path(tempfile.gettempdir()) / "groovamusic"
    temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=temp_dir,
        prefix="song-",
        suffix=".wav",
        delete=False,
    ) as temp_file:
        output_path = Path(temp_file.name)

    max_len = max(10, int(round(duration_seconds * 25 / 4)))
    if backend == "sglang":
        waveform = MODEL.generate(
            style_prompt=style_prompt,
            lyrics=lyrics,
            cot=cot,
            max_len=max_len,
            inference_timesteps=inference_timesteps,
        )
        Msvae(Msvae.encode(waveform, normalize=True)).save(output_path)
        progress(1.0, desc="Generation complete.")
    else:
        stream = MODEL.generate_stream(
            style_prompt=style_prompt,
            lyrics=lyrics,
            cot=cot,
            max_len=max_len,
            inference_timesteps=inference_timesteps,
        )
        with closing(stream), wave.open(str(output_path), "wb") as wav:
            wav.setparams((Msvae.channels, 2, Msvae.sample_rate, 0, "NONE", "not compressed"))
            chunk_count = 0
            for chunk_count, (waveform, final) in enumerate(stream, start=1):
                chunk = Msvae(Msvae.encode(waveform, normalize=False), chunk_count - 1, final)
                wav.writeframes(chunk.pcm)
                progress(
                    min(0.95, 0.25 + (chunk_count * 10 / duration_seconds) * 0.70),
                    desc=f"Generated {chunk_count * 10:.1f}s; decoding audio...",
                )
        progress(1.0, desc="Generation complete.")
    return str(output_path)


def parse_args():
    parser = argparse.ArgumentParser(description="GroovaMusic Gradio app")
    default_model_dir = os.environ.get("MODEL_DIR")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=(
            Path(default_model_dir)
            if default_model_dir
            else DEFAULT_MODEL_DIR
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile instead of eager CUDA execution",
    )
    return parser.parse_args()


example_style, example_lyrics = load_example()
default_model_dir = find_model_dir_from_args()
gpu_status, _ = cuda_status()

with gr.Blocks(title="GroovaMusic") as demo:
    gr.Markdown(
        """
        # GroovaMusic
        Generate a 48 kHz stereo song from a style prompt and structured lyrics.
        """
    )
    gr.Markdown(f"**Device:** {gpu_status}")

    with gr.Row():
        with gr.Column(scale=1):
            model_dir = gr.Textbox(
                label="Model checkpoint directory",
                value=default_model_dir,
                placeholder="/path/to/checkpoint",
            )
            repo_id = gr.Textbox(
                label="Hugging Face model repository",
                value=DEFAULT_REPO_ID,
            )
            backend = gr.Radio(
                choices=["native", "sglang"],
                value="native",
                label="Inference backend",
            )
            cot = gr.Checkbox(
                label="Generate an internal ABC score",
                value=False,
            )
            duration_seconds = gr.Slider(
                minimum=30,
                maximum=400,
                value=180,
                step=30,
                label="Maximum duration (seconds)",
            )
            inference_timesteps = gr.Slider(
                minimum=10,
                maximum=40,
                value=20,
                step=5,
                label="Flow inference steps",
            )
            style_prompt = gr.Textbox(
                label="Style prompt",
                value=example_style,
                lines=4,
            )
            lyrics = gr.Textbox(
                label="Lyrics",
                value=example_lyrics,
                lines=18,
            )
            generate = gr.Button("Generate Music", variant="primary")

        with gr.Column(scale=1):
            audio = gr.Audio(
                label="Generated song",
                type="filepath",
            )

    generate.click(
        fn=generate_music,
        inputs=[
            model_dir,
            repo_id,
            backend,
            style_prompt,
            lyrics,
            cot,
            duration_seconds,
            inference_timesteps,
        ],
        outputs=audio,
    )


if __name__ == "__main__":
    args = parse_args()
    if args.compile:
        os.environ["GROOVA_DISABLE_TORCH_COMPILE"] = "0"
    else:
        os.environ["GROOVA_DISABLE_TORCH_COMPILE"] = "1"
    if args.model_dir:
        model_dir_value = str(args.model_dir)
        os.environ["MODEL_DIR"] = model_dir_value
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )
