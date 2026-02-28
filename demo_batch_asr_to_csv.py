#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import gc
import os
from pathlib import Path
import platform
import time
import warnings

import torch

from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess


AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".wma",
    ".mp4",
}


def resolve_device(requested: str, prefer_mps: bool) -> str:
    if requested:
        requested = requested.strip()
        if requested.startswith("cuda") and not torch.cuda.is_available():
            warnings.warn(f"device={requested} requested but CUDA unavailable, fallback to cpu")
            return "cpu"
        mps_backend = getattr(torch.backends, "mps", None)
        if requested.startswith("mps") and (mps_backend is None or not mps_backend.is_available()):
            warnings.warn(f"device={requested} requested but MPS unavailable, fallback to cpu")
            return "cpu"
        return requested

    if torch.cuda.is_available():
        return "cuda:0"

    # On macOS, MPS is faster but can be less stable for long/large audio batches.
    if platform.system() == "Darwin" and not prefer_mps:
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            warnings.warn("MPS is available, but defaulting to CPU for stability. Use --prefer-mps to enable MPS.")
        return "cpu"

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def collect_audio_files(root_dir: Path) -> list[Path]:
    return sorted(
        [p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS]
    )


def load_processed_names(output_path: Path) -> set[str]:
    done: set[str] = set()
    if not output_path.exists():
        return done
    try:
        with output_path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = (row.get("文件名") or "").strip()
                if name:
                    done.add(name)
    except Exception as exc:
        warnings.warn(f"Failed to read existing CSV for resume: {exc}")
    return done


def join_recognition_text(res: list[dict]) -> str:
    texts: list[str] = []
    for item in res:
        if isinstance(item, dict):
            text = str(item.get("text", "")).strip()
            if text:
                texts.append(text)
    if not texts:
        return ""
    return rich_transcription_postprocess(" ".join(texts))


def safe_release(device: str) -> None:
    gc.collect()
    if device.startswith("mps"):
        mps_backend = getattr(torch, "mps", None)
        if mps_backend is not None:
            try:
                torch.mps.empty_cache()
            except Exception:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch ASR for all audio files in a directory and export as CSV table."
    )
    parser.add_argument(
        "--input-dir",
        default="/Volumes/SSD_1/临时文件",
        help="Directory containing audio files (recursive).",
    )
    parser.add_argument(
        "--output",
        default="asr_results.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output CSV. Default behavior is resume mode.",
    )
    parser.add_argument(
        "--language",
        default="auto",
        choices=["auto", "zh", "en", "yue", "ja", "ko", "nospeech"],
        help="ASR language hint.",
    )
    parser.add_argument(
        "--device",
        default="",
        help="Inference device, e.g. cpu / mps / cuda:0. Empty means auto-detect.",
    )
    parser.add_argument(
        "--prefer-mps",
        action="store_true",
        help="On macOS, prefer mps when available. Default uses cpu for better stability.",
    )
    parser.add_argument(
        "--batch-size-s",
        type=int,
        default=20,
        help="Dynamic batch length in seconds for FunASR generate(). Lower is safer for memory.",
    )
    parser.add_argument(
        "--merge-length-s",
        type=int,
        default=15,
        help="Merge VAD chunks length in seconds.",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=4,
        help="Torch CPU threads. Lower value can reduce memory pressure.",
    )
    parser.add_argument(
        "--use-itn",
        action="store_true",
        help="Enable punctuation and inverse text normalization.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser()
    if not input_dir.exists() or not input_dir.is_dir():
        fallback_dir = Path("/Volumes/SSD_1/临时文件")
        if str(input_dir) == "/Volumes/SSD_1/临时文件夹" and fallback_dir.exists() and fallback_dir.is_dir():
            warnings.warn(f"Input dir not found: {input_dir}, fallback to: {fallback_dir}")
            input_dir = fallback_dir
        else:
            raise FileNotFoundError(f"Input dir not found: {input_dir}")

    audio_files = collect_audio_files(input_dir)
    if not audio_files:
        print(f"No audio files found in: {input_dir}")
        return 0

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    device = resolve_device(args.device, args.prefer_mps)
    print(f"Loading model on device: {device}")
    model_dir = "iic/SenseVoiceSmall"
    model = AutoModel(
        model=model_dir,
        trust_remote_code=True,
        remote_code="./model.py",
        vad_model="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        vad_kwargs={"max_single_segment_time": 30000},
        device=device,
    )

    output_path = Path(args.output).expanduser()
    processed = set() if args.overwrite else load_processed_names(output_path)
    if processed:
        print(f"Resume mode: {len(processed)} files already recorded in {output_path}")

    mode = "w" if args.overwrite or not output_path.exists() else "a"
    write_header = mode == "w"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    total = len(audio_files)
    with output_path.open(mode, newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["文件名", "识别内容"])
            f.flush()
            os.fsync(f.fileno())

        for idx, audio_path in enumerate(audio_files, start=1):
            if audio_path.name in processed:
                print(f"[{idx}/{total}] skip (already done): {audio_path.name}")
                continue

            elapsed = int(time.time() - start_time)
            print(f"[{idx}/{total}] {audio_path} (elapsed: {elapsed}s)")
            text = ""
            try:
                res = model.generate(
                    input=str(audio_path),
                    cache={},
                    language=args.language,
                    use_itn=args.use_itn,
                    batch_size_s=args.batch_size_s,
                    merge_vad=True,
                    merge_length_s=args.merge_length_s,
                )
                text = join_recognition_text(res)
            except Exception as exc:
                text = f"[ERROR] {exc}"
            finally:
                safe_release(device)

            writer.writerow([audio_path.name, text])
            f.flush()
            os.fsync(f.fileno())
            processed.add(audio_path.name)

    print(f"Done. Output written to: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
