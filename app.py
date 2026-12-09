import modal

app = modal.App("video2text-ru")

COMMON_SYSTEM_PACKAGES = ["ffmpeg", "git"]

TORCH_VERSION = "2.6.0"
TORCH_DEPS = [
    f"torch=={TORCH_VERSION}",
    f"torchaudio=={TORCH_VERSION}",
]

# ── ASR: GigaAM v3 с GitHub + torch 2.6 ─────────────────────────────
ASR_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(*COMMON_SYSTEM_PACKAGES)
    # Шаг 1: сначала ставим torch — gigaam увидит уже установленный
    .pip_install(
        *TORCH_DEPS,
        "soundfile==0.13.1",
    )
    # Шаг 2: gigaam с GitHub (v3, без torch-extra, с longform)
    # [longform] тянет pyannote.audio для transcribe_longform
    .pip_install(
        "gigaam[longform] @ git+https://github.com/salute-developers/GigaAM.git",
    )
    # Скачиваем веса модели v3 на этапе сборки Docker-образа:
    .run_commands(
        "python -c 'import gigaam; gigaam.load_model(\"v3_e2e_rnnt\")'"
    )
    .add_local_file("app.py", remote_path="/root/app.py")
)

# # ── VAD: Silero v6, CPU-only ─────────────────────────────────────────
# VAD_IMAGE = (
#     modal.Image.debian_slim(python_version="3.12")
#     .apt_install(*COMMON_SYSTEM_PACKAGES)
#     .pip_install(
#         "silero-vad==6.0.0",
#         "soundfile==0.13.1",
#         *TORCH_DEPS,
#     )
#     .add_local_file("app.py", remote_path="/root/app.py")
# )

# ── VAD: Silero v6, CPU-only, модель запечена в образ ────────────────
VAD_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(*COMMON_SYSTEM_PACKAGES)
    .pip_install(
        "silero-vad==6.0.0",
        "soundfile==0.13.1",
        *TORCH_DEPS,
    )
    # Скачиваем ONNX-модель Silero в образ при сборке,
    # чтобы не тратить время в рантайме
    .run_commands(
        "python -c \""
        "from silero_vad import load_silero_vad; "
        "load_silero_vad(); "
        "print('Silero VAD model cached OK')"
        "\""
    )
    .add_local_file("app.py", remote_path="/root/app.py")
)

# ── Splitter/LLM: только openai-клиент ──────────────────────────────
SPLITTER_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("openai==1.91.0")
    .add_local_file("app.py", remote_path="/root/app.py")
)

NEBIUS_SECRET = modal.Secret.from_name("nebius-secret")
# HF_SECRET не нужен — GigaAM v3 скачивается без HF-токена