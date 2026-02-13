#!/usr/bin/env python3
"""Qwen3-TTS Gradio app for Apple Silicon."""

import os
import sys
import shutil
import time
import wave
import re
import subprocess
import tempfile
import warnings
import logging
from datetime import datetime

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import gradio as gr
except ImportError:
    print("Error: 'gradio' not found. Run: pip install gradio")
    sys.exit(1)

from huggingface_hub import snapshot_download

try:
    from mlx_audio.tts.utils import load_model
    from mlx_audio.tts.generate import generate_audio
except ImportError:
    print("Error: 'mlx_audio' not found. Run: source .venv/bin/activate")
    sys.exit(1)

BASE_DIR = os.getcwd()
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VOICES_DIR = os.path.join(BASE_DIR, "voices")
SAMPLE_RATE = 24000
HF_ORG = "mlx-community"

SIZE_MAP = {
    "Pro (1.7B)": "1.7B",
    "Lite (0.6B)": "0.6B",
}

# Each mode maps to a different model variant and output subfolder.
MODE_MODELS = {
    "custom": {"folder_template": "Qwen3-TTS-12Hz-{size}-CustomVoice-8bit", "subfolder": "CustomVoice"},
    "design": {"folder_template": "Qwen3-TTS-12Hz-{size}-VoiceDesign-8bit", "subfolder": "VoiceDesign"},
    "clone":  {"folder_template": "Qwen3-TTS-12Hz-{size}-Base-8bit",        "subfolder": "Clones"},
}

TAB_TO_MODE = {
    "Custom Voice": "custom",
    "Voice Design": "design",
    "Voice Cloning": "clone",
}

LANGUAGES = {
    "German": "german",
    "English": "english",
    "Spanish": "spanish",
    "French": "french",
    "Portuguese": "portuguese",
}

SPEAKER_MAP = {
    "english": ["Ryan", "Aiden", "Ethan", "Chelsie", "Serena", "Vivian"],
    "chinese": ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric"],
    "japanese": ["Ono_Anna"],
    "korean": ["Sohee"],
}

EMOTION_PRESETS = [
    "Normal tone",
    "Sad and crying, speaking slowly",
    "Excited and happy, speaking very fast",
    "Angry and shouting",
    "Whispering quietly",
]


class ModelManager:
    """Resolves model paths, loads and caches models in memory."""

    def __init__(self):
        self._cache = {}

    def _resolve_path(self, folder_name):
        """Resolve to snapshot subdirectory if downloaded via HuggingFace CLI."""
        full_path = os.path.join(MODELS_DIR, folder_name)
        if not os.path.exists(full_path):
            return None
        snapshots_dir = os.path.join(full_path, "snapshots")
        if os.path.exists(snapshots_dir):
            subfolders = [f for f in os.listdir(snapshots_dir) if not f.startswith(".")]
            if subfolders:
                return os.path.join(snapshots_dir, subfolders[0])
        return full_path

    def resolve_folder(self, mode, size_label):
        size = SIZE_MAP[size_label]
        return MODE_MODELS[mode]["folder_template"].format(size=size)

    def get_available_sizes(self):
        return list(SIZE_MAP.keys())

    def load(self, folder):
        if folder in self._cache:
            logger.info(f"Using cached model: {folder}")
            return self._cache[folder]

        model_path = self._resolve_path(folder)
        if not model_path:
            model_path = self._download(folder)

        logger.info(f"Loading model from {model_path}...")
        try:
            model = load_model(model_path)
            self._cache[folder] = model
            logger.info(f"Model loaded: {folder}")
            return model
        except Exception as e:
            raise gr.Error(f"Failed to load model: {e}")

    def _download(self, folder):
        """Download a model from HuggingFace Hub on first use."""
        repo_id = f"{HF_ORG}/{folder}"
        local_dir = os.path.join(MODELS_DIR, folder)
        gr.Info(f"Downloading {folder}... This may take a few minutes.")
        logger.info(f"Downloading {repo_id} to {local_dir}")
        try:
            snapshot_download(repo_id=repo_id, local_dir=local_dir)
        except Exception as e:
            raise gr.Error(f"Download failed: {e}")
        model_path = self._resolve_path(folder)
        if not model_path:
            raise gr.Error(f"Download completed but model not found at {local_dir}.")
        return model_path


class VoiceStore:
    """Manages saved voice profiles (WAV + optional transcript)."""

    def list(self):
        if not os.path.exists(VOICES_DIR):
            return []
        return sorted(
            f.replace(".wav", "")
            for f in os.listdir(VOICES_DIR)
            if f.endswith(".wav")
        )

    def load_audio(self, voice_name):
        if not voice_name:
            return None
        wav_path = os.path.join(VOICES_DIR, f"{voice_name}.wav")
        return wav_path if os.path.exists(wav_path) else None

    def load_transcript(self, voice_name):
        txt_path = os.path.join(VOICES_DIR, f"{voice_name}.txt")
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        return None

    def save(self, name, audio_path, transcript):
        if not name or not name.strip():
            raise gr.Error("Please provide a voice name.")
        if not audio_path:
            raise gr.Error("Please upload a reference audio file first.")

        safe_name = re.sub(r"[^\w\s-]", "", name).strip().replace(" ", "_")
        if not safe_name:
            raise gr.Error("Invalid voice name.")

        os.makedirs(VOICES_DIR, exist_ok=True)

        wav_path = convert_audio_if_needed(audio_path)
        if not wav_path:
            raise gr.Error("Could not process the audio file.")

        shutil.copy(wav_path, os.path.join(VOICES_DIR, f"{safe_name}.wav"))
        with open(os.path.join(VOICES_DIR, f"{safe_name}.txt"), "w", encoding="utf-8") as f:
            f.write(transcript.strip() if transcript else "")

        logger.info(f"Voice enrolled: {safe_name}")
        return safe_name


def convert_audio_if_needed(input_path):
    """Convert audio to 24 kHz mono WAV via ffmpeg if it isn't already."""
    if not input_path or not os.path.exists(input_path):
        return None

    if os.path.splitext(input_path)[1].lower() == ".wav":
        try:
            with wave.open(input_path, "rb") as f:
                if f.getnchannels() > 0:
                    return input_path
        except wave.Error:
            pass

    temp_wav = os.path.join(tempfile.gettempdir(), f"convert_{int(time.time())}.wav")
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", input_path,
        "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", temp_wav,
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return temp_wav
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise gr.Error("Could not convert audio. Is ffmpeg installed?")


models = ModelManager()
voices = VoiceStore()


def generate_tts(
    active_tab, model_size, text, language,
    speaker, instruct_custom, speed_custom,
    instruct_design, speed_design,
    ref_audio, saved_voice, temperature,
):
    """Route generation to the correct mode based on the active tab."""
    if not text or not text.strip():
        raise gr.Error("Please enter some text to speak.")

    mode = TAB_TO_MODE.get(active_tab, "custom")
    folder = models.resolve_folder(mode, model_size)
    lang_code = LANGUAGES.get(language, "english")
    subfolder = MODE_MODELS[mode]["subfolder"]

    model = models.load(folder)
    temp_dir = tempfile.mkdtemp()

    try:
        kwargs = {
            "model": model,
            "text": text.strip(),
            "lang_code": lang_code,
            "output_path": temp_dir,
            "join_audio": True,
            "temperature": temperature,
            "verbose": True,
        }

        if mode == "custom":
            kwargs["voice"] = speaker or "Vivian"
            kwargs["instruct"] = instruct_custom or "Normal tone"
            kwargs["speed"] = speed_custom
        elif mode == "design":
            if not instruct_design or not instruct_design.strip():
                raise gr.Error("Please provide a voice description.")
            kwargs["instruct"] = instruct_design
            kwargs["speed"] = speed_design
        elif mode == "clone":
            audio_path = None
            ref_text = None

            if saved_voice:
                audio_path = voices.load_audio(saved_voice)
                ref_text = voices.load_transcript(saved_voice)
            elif ref_audio:
                audio_path = convert_audio_if_needed(ref_audio)

            if not audio_path:
                raise gr.Error("Please upload a reference audio or select a saved voice.")

            kwargs["ref_audio"] = audio_path
            if ref_text:
                kwargs["ref_text"] = ref_text

        logger.info(f"Generating: mode={mode}, size={model_size}, lang={lang_code}")
        generate_audio(**kwargs)

        output_file = _find_output(temp_dir)
        _save_output(output_file, subfolder, text)
        return output_file

    except gr.Error:
        raise
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise gr.Error(f"Generation failed: {e}")


def _find_output(temp_dir):
    """Find the generated WAV in a temp directory (join_audio produces audio.wav)."""
    output_file = os.path.join(temp_dir, "audio.wav")
    if os.path.exists(output_file):
        return output_file
    wav_files = sorted(f for f in os.listdir(temp_dir) if f.endswith(".wav"))
    if wav_files:
        return os.path.join(temp_dir, wav_files[0])
    raise gr.Error("No audio was generated. Check the logs for errors.")


def _save_output(output_file, subfolder, text):
    """Copy generated audio to the outputs/ directory."""
    save_dir = os.path.join(OUTPUT_DIR, subfolder)
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%H-%M-%S")
    clean_text = re.sub(r"[^\w\s-]", "", text)[:20].strip().replace(" ", "_") or "audio"
    save_name = f"{timestamp}_{clean_text}.wav"
    shutil.copy(output_file, os.path.join(save_dir, save_name))
    logger.info(f"Saved: outputs/{subfolder}/{save_name}")


def _update_speakers(language):
    lang_code = LANGUAGES.get(language, "english")
    speakers = SPEAKER_MAP.get(lang_code, [])
    if not speakers:
        speakers = sorted(set(s for names in SPEAKER_MAP.values() for s in names))
    return gr.update(choices=speakers, value=speakers[0] if speakers else "Vivian")


def _ensure_model(active_tab, model_size):
    """Download the model for the current tab + size if not already present."""
    mode = TAB_TO_MODE.get(active_tab, "custom")
    folder = models.resolve_folder(mode, model_size)
    models.load(folder)


def _enroll_and_refresh(name, audio_path, transcript):
    safe_name = voices.save(name, audio_path, transcript)
    return f"Voice '{safe_name}' saved.", gr.update(choices=voices.list(), value=safe_name)


def create_app():
    available_sizes = models.get_available_sizes()

    with gr.Blocks(
        title="Qwen3-TTS",
        theme=gr.themes.Soft(
            font=(gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"),
            radius_size=gr.themes.sizes.radius_sm,
        ),
        css="""
        html { overflow-y: scroll; }
        .gradio-container { width: min(720px, 100%); max-width: none !important; margin: auto; }
        .tabitem > div { min-width: 0 !important; }
        .header { text-align: center; padding: 12px 0 4px 0; }
        .header p { color: #666; }
        footer { display: none !important; }
        """,
    ) as app:
        active_tab = gr.State("Custom Voice")

        gr.Markdown(
            "# Qwen3-TTS\nText-to-speech on Apple Silicon, powered by MLX",
            elem_classes=["header"],
        )

        model_size = gr.Radio(
            choices=available_sizes,
            value=available_sizes[0] if available_sizes else "Pro (1.7B)",
            label="Model size",
            info="Pro: higher quality, ~6 GB RAM. Lite: faster, ~3 GB RAM.",
        )

        text_input = gr.Textbox(
            value="Hello! This is a test of the Qwen3 text-to-speech system.",
            label="Text to speak",
            placeholder="Type or paste the text you want to convert to speech...",
            max_lines=10,
            lines=5,
        )

        language = gr.Dropdown(
            choices=list(LANGUAGES.keys()),
            value="English",
            label="Language",
            info="Determines pronunciation and available speakers.",
        )

        with gr.Tabs() as tabs:
            with gr.Tab("Custom Voice", id="custom"):
                gr.Markdown(
                    "Choose a preset speaker and control their emotion "
                    "and speed. Best for consistent, repeatable results."
                )
                speaker = gr.Dropdown(
                    choices=SPEAKER_MAP.get("english", []),
                    value="Vivian",
                    label="Speaker",
                    info="Available speakers depend on the selected language.",
                )
                instruct_custom = gr.Textbox(
                    value="Normal tone",
                    label="Emotion and style",
                    placeholder="e.g. 'Excited and happy, speaking very fast'",
                    info="Describe how the speaker should sound.",
                )
                gr.Examples(
                    examples=[[e] for e in EMOTION_PRESETS],
                    inputs=[instruct_custom],
                    label="Quick presets",
                )
                speed_custom = gr.Slider(
                    minimum=0.5, maximum=2.0, step=0.1, value=1.0,
                    label="Speed (1.0x = normal)",
                    info="0.5x = half speed, 2.0x = double speed.",
                )

            with gr.Tab("Voice Design", id="design"):
                gr.Markdown(
                    "Describe a voice in plain language and the model "
                    "will create it. No reference audio needed."
                )
                instruct_design = gr.Textbox(
                    value="",
                    label="Voice description",
                    placeholder="e.g. 'A warm, deep male voice with a British accent, speaking calmly'",
                    info="Be specific: gender, age, accent, tone, pace.",
                    lines=3,
                )
                speed_design = gr.Slider(
                    minimum=0.5, maximum=2.0, step=0.1, value=1.0,
                    label="Speed (1.0x = normal)",
                    info="0.5x = half speed, 2.0x = double speed.",
                )

            with gr.Tab("Voice Cloning", id="clone"):
                gr.Markdown(
                    "Clone a voice from a short audio sample. "
                    "5-10 seconds of clean speech works best."
                )
                saved_voices_dropdown = gr.Dropdown(
                    choices=voices.list(),
                    label="Saved voices",
                    info="Previously saved voice profiles.",
                    value=None,
                )
                gr.Markdown("---")
                ref_audio = gr.Audio(
                    type="filepath",
                    label="Reference audio",
                    sources=["upload", "microphone"],
                )
                with gr.Accordion("Save this voice for later", open=False):
                    enroll_name = gr.Textbox(
                        label="Voice name",
                        placeholder="e.g. 'Alex', 'Mom', 'Narrator'",
                        info="A short name to identify this voice.",
                    )
                    enroll_transcript = gr.Textbox(
                        label="Transcript of reference audio",
                        placeholder="Type exactly what is said in the reference audio...",
                        info="Providing a transcript improves cloning quality.",
                        lines=2,
                    )
                    enroll_btn = gr.Button("Save Voice", variant="secondary")
                    enroll_status = gr.Textbox(label="", interactive=False, show_label=False)

        with gr.Accordion("Advanced", open=False):
            temperature = gr.Slider(
                minimum=0.1, maximum=2.0, step=0.05, value=0.7,
                label="Temperature",
                info="Lower = more consistent, higher = more varied.",
            )

        run_btn = gr.Button("Generate Speech", variant="primary", size="lg")
        audio_output = gr.Audio(label="Generated speech", interactive=False)

        tabs.select(
            fn=on_tab_select, outputs=[active_tab],
        ).then(
            fn=_ensure_model, inputs=[active_tab, model_size],
        )

        model_size.change(
            fn=_ensure_model, inputs=[active_tab, model_size],
        )

        language.change(
            fn=_update_speakers,
            inputs=[language],
            outputs=[speaker],
        )

        saved_voices_dropdown.change(
            fn=voices.load_audio,
            inputs=[saved_voices_dropdown],
            outputs=[ref_audio],
        )

        run_btn.click(
            fn=generate_tts,
            inputs=[
                active_tab, model_size, text_input, language,
                speaker, instruct_custom, speed_custom,
                instruct_design, speed_design,
                ref_audio, saved_voices_dropdown, temperature,
            ],
            outputs=[audio_output],
        )

        enroll_btn.click(
            fn=_enroll_and_refresh,
            inputs=[enroll_name, ref_audio, enroll_transcript],
            outputs=[enroll_status, saved_voices_dropdown],
        )

    return app


def on_tab_select(evt: gr.SelectData):
    return evt.value


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VOICES_DIR, exist_ok=True)
    app = create_app()
    app.launch(server_name="127.0.0.1", server_port=7860, show_error=True)
