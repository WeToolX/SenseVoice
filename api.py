# Set device with environment:
# export SENSEVOICE_DEVICE=cpu
# export SENSEVOICE_DEVICE=cuda:0
# export SENSEVOICE_PREFER_MPS=1

import gc
import os
import platform
import re
import warnings
from enum import Enum
from io import BytesIO
from typing import List

import torch
import torchaudio
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from typing_extensions import Annotated

TARGET_FS = 16000
BATCH_SIZE_S = int(os.getenv("SENSEVOICE_BATCH_SIZE_S", "20"))
MERGE_LENGTH_S = int(os.getenv("SENSEVOICE_MERGE_LENGTH_S", "15"))
NUM_THREADS = int(os.getenv("SENSEVOICE_NUM_THREADS", "4"))


class Language(str, Enum):
    auto = "auto"
    zh = "zh"
    en = "en"
    yue = "yue"
    ja = "ja"
    ko = "ko"
    nospeech = "nospeech"


model_dir = "iic/SenseVoiceSmall"


def resolve_device() -> str:
    requested = os.getenv("SENSEVOICE_DEVICE", "").strip()
    prefer_mps = os.getenv("SENSEVOICE_PREFER_MPS", "0").strip().lower() in {"1", "true", "yes"}

    # Explicit request always has highest priority.
    if requested:
        if requested.startswith("cuda") and not torch.cuda.is_available():
            warnings.warn(f"SENSEVOICE_DEVICE={requested} requested but CUDA unavailable; fallback to cpu.")
            return "cpu"
        mps_backend = getattr(torch.backends, "mps", None)
        if requested.startswith("mps") and (mps_backend is None or not mps_backend.is_available()):
            warnings.warn(f"SENSEVOICE_DEVICE={requested} requested but MPS unavailable; fallback to cpu.")
            return "cpu"
        return requested

    # Prefer CUDA automatically when available.
    if torch.cuda.is_available():
        return "cuda:0"

    # On macOS, default to CPU for stability on long/batch workloads.
    mps_backend = getattr(torch.backends, "mps", None)
    if platform.system() == "Darwin":
        if mps_backend is not None and mps_backend.is_available() and prefer_mps:
            return "mps"
        if mps_backend is not None and mps_backend.is_available() and not prefer_mps:
            warnings.warn("MPS available but disabled by default for stability. Set SENSEVOICE_PREFER_MPS=1 to enable.")
        return "cpu"

    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def release_memory(device: str) -> None:
    gc.collect()
    if device.startswith("mps"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
    if device.startswith("cuda"):
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def merge_asr_text(result_items: list) -> str:
    texts = []
    for item in result_items:
        if isinstance(item, dict):
            text = str(item.get("text", "")).strip()
            if text:
                texts.append(text)
    return " ".join(texts).strip()


if NUM_THREADS > 0:
    torch.set_num_threads(NUM_THREADS)

DEVICE = resolve_device()
model = AutoModel(
    model=model_dir,
    trust_remote_code=True,
    remote_code="./model.py",
    vad_model="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
    vad_kwargs={"max_single_segment_time": 30000},
    device=DEVICE,
)

print(f"[SenseVoice] device={DEVICE}, batch_size_s={BATCH_SIZE_S}, merge_length_s={MERGE_LENGTH_S}, num_threads={NUM_THREADS}")

regex = r"<\|.*\|>"

app = FastAPI()


def _load_waveform_16k(upload: UploadFile):
    file_io = BytesIO(upload.file.read())
    waveform, audio_fs = torchaudio.load(file_io)
    if audio_fs != TARGET_FS:
        resampler = torchaudio.transforms.Resample(orig_freq=audio_fs, new_freq=TARGET_FS)
        waveform = resampler(waveform)
    waveform = waveform.mean(0).to(torch.float32).cpu().numpy()
    return waveform


@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <!DOCTYPE html>
    <html>
        <head>
            <meta charset=utf-8>
            <title>Api information</title>
        </head>
        <body>
            <a href='./docs'>Documents of API</a>
        </body>
    </html>
    """


@app.post("/api/v1/asr")
async def turn_audio_to_text(
    files: Annotated[List[UploadFile], File(description="wav or mp3 audios in 16KHz")],
    keys: Annotated[str, Form(description="name of each audio joined with comma")] = None,
    lang: Annotated[Language, Form(description="language of audio content")] = "auto",
):
    if lang == "":
        lang = "auto"

    if not keys:
        key_list = [f.filename for f in files]
    else:
        key_list = [k.strip() for k in keys.split(",") if k.strip()]
        if len(key_list) < len(files):
            key_list.extend([f.filename for f in files[len(key_list) :]])

    results = []
    for idx, file in enumerate(files):
        raw_text = ""
        try:
            file.file.seek(0)
            audio_input = _load_waveform_16k(file)
            res = model.generate(
                input=audio_input,
                cache={},
                language=lang,
                use_itn=False,
                batch_size_s=BATCH_SIZE_S,
                merge_vad=True,
                merge_length_s=MERGE_LENGTH_S,
            )
            raw_text = merge_asr_text(res)
        except Exception as exc:
            raw_text = f"[ERROR] {exc}"
        finally:
            release_memory(DEVICE)

        result_text = rich_transcription_postprocess(raw_text) if raw_text else ""
        results.append(
            {
                "key": key_list[idx] if idx < len(key_list) else file.filename,
                "raw_text": raw_text,
                "clean_text": re.sub(regex, "", raw_text, 0, re.MULTILINE),
                "text": result_text,
            }
        )

    return {"result": results}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=50000)
