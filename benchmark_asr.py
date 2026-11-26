"""Compare Mandarin ASR engines on a directory of public clips with references."""
import argparse
import json
import math
import statistics
import time
import unicodedata
from pathlib import Path

from opencc import OpenCC

from gateway import decode_audio

CONVERTER = OpenCC("t2s")


def normalize(text):
    normalized = CONVERTER.convert(unicodedata.normalize("NFKC", text)).lower()
    return "".join(character for character in normalized if character.isalnum())


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for index, left in enumerate(reference, start=1):
        row = [index]
        for column, right in enumerate(hypothesis, start=1):
            row.append(min(previous[column] + 1, row[-1] + 1, previous[column - 1] + (left != right)))
        previous = row
    return previous[-1]


def recognizer(args):
    if args.engine == "sensevoice":
        import sherpa_onnx

        recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(args.model / "model.int8.onnx"),
            tokens=str(args.model / "tokens.txt"),
            num_threads=args.threads,
            language="zh",
            use_itn=True,
        )

        def transcribe(samples):
            stream = recognizer.create_stream()
            stream.accept_waveform(16_000, samples)
            recognizer.decode_stream(stream)
            return stream.result.text

        return transcribe

    from faster_whisper import WhisperModel

    model = WhisperModel(str(args.model), device="cpu", compute_type="int8", cpu_threads=args.threads,
                         local_files_only=True)

    def transcribe(samples):
        segments, _ = model.transcribe(samples, language="zh", beam_size=5, condition_on_previous_text=False)
        return "".join(segment.text for segment in segments)

    return transcribe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["sensevoice", "whisper"])
    parser.add_argument("model", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    samples = json.loads((args.fixtures / "references.json").read_text())
    started = time.monotonic()
    run = recognizer(args)
    init_seconds = time.monotonic() - started
    edits, reference_count = 0, 0
    timings = []
    audio_seconds = 0
    for index, sample in enumerate(samples):
        start = time.monotonic()
        data = decode_audio((args.fixtures / sample["file"]).read_bytes())
        hypothesis = normalize(run(data))
        elapsed = time.monotonic() - start
        reference = normalize(sample["ref"])
        if not reference:
            raise ValueError("Reference is empty after normalization")
        edits += edit_distance(reference, hypothesis)
        reference_count += len(reference)
        if index == 0:
            cold = elapsed
        else:
            timings.append(elapsed)
        audio_seconds += len(data) / 16_000
    ordered = sorted(timings)
    p95 = ordered[math.ceil(len(ordered) * 0.95) - 1]
    print(json.dumps({
        "engine": args.engine, "threads": args.threads, "samples": len(samples), "audio_s": round(audio_seconds, 3),
        "reference_chars": reference_count, "edits": edits, "cer_percent": round(edits * 100 / reference_count, 2),
        "initialize_s": round(init_seconds, 3), "first_request_s": round(cold, 3),
        "warm_p50_s": round(statistics.median(timings), 3), "warm_p95_nearest_rank_s": round(p95, 3),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
