"""Audio access: conversion to 16 kHz mono WAV, random access reads and chunk planning."""
from __future__ import annotations

import os
import subprocess
import wave

import numpy as np

SR = 16000
# The plugin passes the ffmpeg path it found (GUI apps may not have it on PATH).
FFMPEG = os.environ.get("MT_FFMPEG") or "ffmpeg"


def _is_wav16k_mono(path: str) -> bool:
    try:
        with wave.open(path, "rb") as f:
            return f.getframerate() == SR and f.getnchannels() == 1 and f.getsampwidth() == 2
    except Exception:
        return False


def to_wav16k(path: str, tmpdir: str) -> str:
    """16 kHz mono s16 WAV (converted with ffmpeg unless it already is one)."""
    if _is_wav16k_mono(path):
        return path
    out = os.path.join(tmpdir, os.path.basename(path) + ".16k.wav")
    try:
        subprocess.run(
            [FFMPEG, "-nostdin", "-y", "-loglevel", "error", "-i", path,
             "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", out],
            check=True,
        )
    except FileNotFoundError:
        raise RuntimeError(
            f"ffmpeg was not found (tried {FFMPEG!r}). Install it (macOS: brew install ffmpeg) "
            "and set its path in the plugin settings.")
    return out


class Wav:
    """Random access to a 16 kHz mono s16 WAV without loading it whole."""

    def __init__(self, path: str):
        self.f = wave.open(path, "rb")
        self.frames = self.f.getnframes()
        self.duration = self.frames / SR

    def read(self, start: float, end: float) -> np.ndarray:
        a = max(0, int(start * SR))
        b = min(self.frames, int(end * SR))
        self.f.setpos(a)
        data = self.f.readframes(max(0, b - a))
        return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

    def close(self) -> None:
        self.f.close()


def quietest_point(audio: np.ndarray, offset: float = 0.0) -> float:
    """Time (s, + offset) of the centre of the quietest 200 ms window in `audio`."""
    hop = SR // 5
    n = len(audio) // hop
    if not n:
        return offset + len(audio) / SR
    energy = (audio[: n * hop].reshape(n, hop) ** 2).mean(axis=1)
    return offset + (int(energy.argmin()) + 0.5) * 0.2


def plan_chunks(wav: Wav, chunk_sec: float, search: float = 60.0) -> list[tuple[float, float]]:
    """Split into ~chunk_sec pieces, cutting at the quietest 200 ms in the minute before each boundary."""
    dur = wav.duration
    cuts = [0.0]
    t = chunk_sec
    while t < dur - chunk_sec * 0.25:
        ws = max(cuts[-1] + 1.0, t - search)
        cut = quietest_point(wav.read(ws, t), ws)
        cuts.append(cut)
        t = cut + chunk_sec
    cuts.append(dur)
    return list(zip(cuts[:-1], cuts[1:]))
