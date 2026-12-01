"""Small local HTTP server wrapping the pipeline as background jobs.

    uv run python server.py --port 8765

Only listens on 127.0.0.1. One job runs at a time (GPU), others queue.
"""
from __future__ import annotations

import argparse
import sys
import threading
import traceback
import uuid
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import asr
import pipeline

app = FastAPI()
jobs: dict[str, dict] = {}
job_lock = threading.Lock()


def _release_if_idle(busy_job: bool = False) -> None:
    """Free the Whisper model (GPU memory for diarization and Ollama) unless another job is about to need it."""
    if job_lock.locked() and not busy_job:
        return
    asr.release()


class JobRequest(BaseModel):
    mic: str
    system: Optional[str] = None
    me: str = "Me"
    language: Optional[str] = None
    whisper_model: str = "large-v3"
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None


def _worker(job_id: str, req: JobRequest) -> None:
    job = jobs[job_id]

    def progress(stage: str, frac: float) -> None:
        job["stage"], job["progress"] = stage, frac

    with job_lock:
        job["status"] = "running"
        try:
            job["result"] = pipeline.run(
                req.mic, req.system, req.me, req.language, req.whisper_model, req.min_speakers, req.max_speakers, progress,
                after_asr=lambda: _release_if_idle(busy_job=True))
            job["status"] = "done"
        except Exception as e:
            traceback.print_exc()
            job["status"], job["error"] = "error", str(e)
    _release_if_idle()


@app.get("/health")
def health():
    device = asr.pick_device()
    cuda = device == "cuda"
    return {"ok": True, "cuda": cuda, "asr": device,
            "gpu": asr.gpu_name() if cuda else None,
            "platform": sys.platform}


@app.post("/jobs")
def create_job(req: JobRequest):
    job_id = uuid.uuid4().hex
    jobs[job_id] = {"status": "queued", "stage": "queued", "progress": 0.0}
    threading.Thread(target=_worker, args=(job_id, req), daemon=True).start()
    return {"id": job_id}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "unknown job")
    job = jobs[job_id]
    if job["status"] in ("done", "error"):
        jobs.pop(job_id)  # deliver result once
    return job


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
