import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def _run_ffmpeg(cmd: list[str]) -> None:
    """Запустить ffmpeg-команду с корректным логированием ошибок."""
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {result.returncode}):\n{result.stderr.decode()}"
        )


def probe_audio(video_path: str) -> dict:
    """Проверить наличие аудиодорожки через ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type,duration,sample_rate",
        "-of", "json",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.decode()}")
    import json
    data = json.loads(result.stdout.decode())
    if not data.get("streams"):
        raise ValueError(f"Файл {video_path!r} не содержит аудиодорожки")
    return data["streams"][0]


def extract_audio(video_path: str, output_path: str) -> str:
    """Извлечь аудио и ресэмплировать в 16kHz mono PCM."""
    probe_audio(video_path)  # упасть рано, если нет аудио
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ac", "1",
        "-ar", "16000",
        output_path,
    ]
    logger.info(f"Extracting audio: {video_path} → {output_path}")
    _run_ffmpeg(cmd)
    return output_path


def split_audio_by_segments(
    audio_path: str,
    segments: list[dict],
    output_dir: str,
) -> list[str]:
    """Нарезать аудио по сегментам VAD → список путей к WAV-чанкам."""
    paths = []
    for i, seg in enumerate(segments):
        out = Path(output_dir) / f"chunk_{i:04d}.wav"
        cmd = [
            "ffmpeg", "-y",
            "-i", audio_path,
            "-ss", str(seg["start"]),
            "-to", str(seg["end"]),
            "-acodec", "pcm_s16le",
            "-ac", "1",
            "-ar", "16000",
            str(out),
        ]
        _run_ffmpeg(cmd)
        paths.append(str(out))
        logger.debug(f"  chunk {i:04d}: {seg['start']:.2f}s – {seg['end']:.2f}s")
    return paths