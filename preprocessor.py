import subprocess
from pathlib import Path


def extract_audio(video_path: str, output_path: str) -> str:
    """Extract audio track and resample to 16kHz mono PCM."""
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ac", "1",
        "-ar", "16000",
        output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


def split_audio_by_segments(
    audio_path: str,
    segments: list[dict],
    output_dir: str,
) -> list[str]:
    """Extract individual audio segments as WAV files."""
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
        subprocess.run(cmd, check=True, capture_output=True)
        paths.append(str(out))
    return paths
