"""CPU and file validity measurements for the local speech pipeline."""
import argparse
import io
import json
import math
import resource
import statistics
import time
import wave
from pathlib import Path

from gateway import Providers

PROMPTS = (
    "客厅温度是二十三度。",
    "客厅二氧化碳一千二百一十八 ppm，温度二十三点五度。",
    "客厅的风扇现在是百分之四十。",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sensevoice", type=Path)
    parser.add_argument("kokoro", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    providers = Providers(args.sensevoice, args.kokoro, "zh", {"female": 3, "male": 58})
    initialized = time.monotonic() - start
    checks = []
    for index, phrase in enumerate(PROMPTS):
        for voice in providers.voices:
            started = time.monotonic()
            data = providers.speak(phrase, voice, 1.0, "wav")
            elapsed = time.monotonic() - started
            with wave.open(io.BytesIO(data), "rb") as container:
                duration = container.getnframes() / container.getframerate()
                if not 0.2 <= duration <= 20 or container.getframerate() != 24_000:
                    raise ValueError("Generated audio has an unexpected duration or sample rate")
            recognized = providers.transcribe(data)
            checks.append({"case": index + 1, "voice": voice, "compute_s": round(elapsed, 3),
                           "audio_s": round(duration, 3), "back_transcript": recognized})
    times = sorted(case["compute_s"] for case in checks[1:])
    print(json.dumps({
        "runtime": "sherpa-onnx SenseVoice INT8 and Kokoro zh v1.1 INT8",
        "initialize_s": round(initialized, 3), "first_request_s": checks[0]["compute_s"],
        "warm_p50_s": round(statistics.median(times), 3),
        "warm_p95_nearest_rank_s": times[math.ceil(0.95 * len(times)) - 1],
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "checks": checks,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
