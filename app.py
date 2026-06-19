import modal

app = modal.App("video2text-ru")

COMMON_SYSTEM_PACKAGES = ["ffmpeg"]

TORCH_DEPS = [
    # "torch==2.8.0",
    # "torchaudio==2.8.0",
    "torch",
    "torchaudio",
]

ASR_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(*COMMON_SYSTEM_PACKAGES)
    .pip_install(
        *TORCH_DEPS,
        # "transformers==4.57.1",
        # "pyannote.audio==4.0.0",
        # "torchcodec==0.7.0",
        # "gigaam==0.3.0",
        "transformers",
        "pyannote.audio",
        "torchcodec",
        "gigaam",
    )
)

VAD_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(*COMMON_SYSTEM_PACKAGES)
    .pip_install(
        *TORCH_DEPS,
        # "pyannote.audio==4.0.0",
        # "torchcodec==0.7.0",
        "pyannote.audio",
        "torchcodec",
    )
)

NEBIUS_SECRET = modal.Secret.from_name("nebius-secret")
HF_SECRET = modal.Secret.from_name("hf-secret")

SPLITTER_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("openai")
    # Прикрепляем app.py, чтобы облачный воркер его увидел
    .add_local_file("app.py", remote_path="/root/app.py")
)
