# main.py
import os
import tempfile
from typing import List

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, validator
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from pydub import AudioSegment  # requires ffmpeg installed

load_dotenv()

app = FastAPI(title="TTS Synth Server", version="1.1")

# CORS (loose for dev; tighten in prod)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Config ----------
DEFAULT_MODEL = "eleven_multilingual_v2"
VALID_MODELS = {
    "eleven_multilingual_v2",
    "eleven_flash_v2_5",
    "eleven_turbo_v2_5",
}
DEFAULT_OUTPUT_FORMAT = "mp3_44100_128"

# ---------- Schemas ----------
class Line(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    voice_id: str = Field(..., description="ElevenLabs voice ID")
    model_id: str = Field(
        DEFAULT_MODEL,
        description=f"Model ID; one of {sorted(list(VALID_MODELS))}. Invalid values will fall back to {DEFAULT_MODEL}.",
    )
    output_format: str = Field(
        DEFAULT_OUTPUT_FORMAT,
        description="Audio format, e.g. mp3_44100_128",
    )

class SynthesisRequest(BaseModel):
    conversation: List[Line]
    slow_down: bool = False
    speed: float = Field(0.9, ge=0.5, le=1.5, description="Playback speed if slow_down=True")
    filename: str = Field("final_conversation.mp3", description="Filename of the merged MP3")

    @validator("conversation")
    def must_have_lines(cls, v):
        if not v:
            raise ValueError("conversation cannot be empty")
        return v

# ---------- Helpers ----------
def get_client_from_env() -> ElevenLabs:
    api_key = os.getenv("API_KEY")
    if not api_key:
        raise HTTPException(status_code=400, detail="Environment variable API_KEY is not set.")
    return ElevenLabs(api_key=api_key)

def cleanup_paths(paths: List[str]) -> None:
    for p in paths:
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass

# ---------- Route ----------
@app.post("/synthesize", response_class=FileResponse)
def synthesize(req: SynthesisRequest, bg: BackgroundTasks):
    client = get_client_from_env()

    temp_dir = tempfile.mkdtemp(prefix="tts_")
    chunk_paths: List[str] = []

    # Generate per-line audio
    try:
        for idx, line in enumerate(req.conversation, start=1):
            # bullet-proof model selection
            use_model = line.model_id if line.model_id in VALID_MODELS else DEFAULT_MODEL
            use_format = line.output_format or DEFAULT_OUTPUT_FORMAT

            gen = client.text_to_speech.convert(
                text=line.text,
                voice_id=line.voice_id,
                model_id=use_model,
                output_format=use_format,
            )

            chunk_path = os.path.join(temp_dir, f"line_{idx}.mp3")
            with open(chunk_path, "wb") as f:
                for b in gen:
                    f.write(b)
            chunk_paths.append(chunk_path)
    except Exception as e:
        cleanup_paths(chunk_paths)
        raise HTTPException(status_code=500, detail=f"ElevenLabs TTS failed: {e}")

    # Merge chunks
    try:
        combined = AudioSegment.silent(duration=0)
        for p in chunk_paths:
            seg = AudioSegment.from_file(p)
            if req.slow_down:
                new_rate = int(seg.frame_rate * req.speed)
                slowed = seg._spawn(seg.raw_data, overrides={"frame_rate": new_rate})
                seg = slowed.set_frame_rate(seg.frame_rate)
            combined += seg

        final_path = os.path.join(temp_dir, req.filename or "final_conversation.mp3")
        combined.export(final_path, format="mp3")
    except Exception as e:
        cleanup_paths(chunk_paths)
        raise HTTPException(status_code=500, detail=f"Audio merge/export failed: {e}")
    finally:
        # remove per-line chunks
        cleanup_paths(chunk_paths)

    # Cleanup the final file and directory after response is sent
    def _cleanup_all():
        try:
            if os.path.exists(final_path):
                os.remove(final_path)
        except Exception:
            pass
        try:
            os.rmdir(temp_dir)
        except Exception:
            pass

    bg.add_task(_cleanup_all)

    return FileResponse(
        final_path,
        media_type="audio/mpeg",
        filename=os.path.basename(final_path),
    )

# ---------- Dev entry ----------
# Run with: uvicorn main:app --host 0.0.0.0 --port 8000
