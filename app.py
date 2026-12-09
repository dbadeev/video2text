import modal

app = modal.App("video2text-ru")

COMMON_SYSTEM_PACKAGES = ["ffmpeg", "git"]
TORCH_VERSION = "2.6.0"
TORCH_DEPS = [f"torch=={TORCH_VERSION}", f"torchaudio=={TORCH_VERSION}"]

# После первого успешного прогона закрепите SHA коммита GigaAM (git rev-parse HEAD),
# чтобы образ был воспроизводимым. v4 доступна в main (релиз 27.11.2026).
GIGAAM_REF = "main"
GIGAAM_MODEL = "v4_rnnt"  # dual-head: e2e (с пунктуацией) + raw

ASR_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(*COMMON_SYSTEM_PACKAGES)
    .pip_install(*TORCH_DEPS, "soundfile==0.13.1", "numpy<2.3")
    .pip_install(f"gigaam[torch] @ git+https://github.com/salute-developers/GigaAM.git@{GIGAAM_REF}")
    # веса качаются на этапе сборки образа (холодный старт быстрее)
    .run_commands(f"python -c 'import gigaam; gigaam.load_model(\"{GIGAAM_MODEL}\")'")
    .add_local_file("app.py", remote_path="/root/app.py")
)

VAD_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(*COMMON_SYSTEM_PACKAGES)
    .pip_install("silero-vad==6.0.0", "soundfile==0.13.1", *TORCH_DEPS)
    .run_commands("python -c \"from silero_vad import load_silero_vad; load_silero_vad()\"")
    .add_local_file("app.py", remote_path="/root/app.py")
)

SPLITTER_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("openai==1.91.0")
    .add_local_file("app.py", remote_path="/root/app.py")
    .add_local_python_source("textproc")
)

NEBIUS_SECRET = modal.Secret.from_name("nebius-secret")
