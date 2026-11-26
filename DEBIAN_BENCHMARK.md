# CR-20261122-007 — Debian Voice Gateway CPU feasibility check

Status approved and executed on 2026-11-22. This is a bounded benchmark
on the intended host ahead of a separate service deployment.

## Target and current state

Use the existing pinned SSH path from dev-host to
operator@voice-host.example.lan (192.0.2.10). The read on 2026-11-22
verified four KVM vCPUs with SSE4.1 and SSE4.2, no guest AVX, AVX2 or FMA,
no GPU device, 15.6 GiB total and 8.5 GiB available memory at the observation.
The root filesystem had 23 GiB free. Host Python 3.11.2 and glibc 2.36 are
installed. The account's systemd manager has CPU, memory and PID
controllers delegated.

## Approved action if accepted

1. Verify target and authorized access, free space, a quiet load window,
   memory headroom, cgroup controls and critical service listeners. A gate
   failure stops the run. Require at least 4 GiB available RAM, 3 GiB free
   on /var/tmp and one-minute load below 2.
2. Transfer and verify the exact package in the [package](#package) section.
   Create only /var/tmp/homeview-voice-bench-CR-20261122-007 as a mode 0700
   scratch directory. Store the package and unpacked files there, under a
   combined 2 GiB disk budget. Use the wheel-target directory through
   PYTHONPATH with the existing /usr/bin/python3. Asset archives and public
   FLEURS data are bundled locally.
3. Use one transient user service named homeview-voice-bench-CR-20261122-007
   with CPUQuota=200%, MemoryMax=2G, MemorySwapMax=0, TasksMax=32,
   RuntimeMaxSec=360 and NoNewPrivileges=yes. Use the SSH user's existing
   user manager. Before running inference, read the unit's effective
   cpu.max, memory.max, memory.swap.max and pids.max to verify the caps.
   Limit model inference to two threads. Run the local benchmark scripts
   sequentially. The inference scripts open neither an HTTP listener nor a
   cloud request. The unit is collected after the run.
4. Record model initialization, first request, warm p50 and nearest-rank
   p95, real-time factor from audio duration, peak memory, CER and
   number/room/unit checks. Check for SIGILL, resource-cap failures and
   adverse host/service change. The public clips are the same 12 FLEURS
   Mandarin samples used on Fedora. TTS uses three synthetic utterances in
   two voices. Real acoustic and listener validation are separate.
5. Remove only this unit and its exact owned scratch directory. Confirm the
   old listeners, existing services and deployment sources are untouched.

This request covers no application installation, Docker access or
privilege changes, production listener, CPU feature change, actual user
speech, credentials, cloud call, or AstrBot change. A failed or timed-out
benchmark is reported with its reason. If local TTS is slow, the API
contract remains intact and the gateway can select a different TTS provider
after a separate decision.

## Package

Runtime wheels in the bundle were resolved on Fedora for CPython 3.11,
x86_64-manylinux_2_36. Core pins are sherpa-onnx and sherpa-onnx-core
1.12.39, PyAV 17.1.0, NumPy 2.2.6, FastAPI 0.124.4 and OpenCC
0.1.7. Additional wheels are packaged in the artifact and its full digest
fixes the exact versions. Debian does not contact package or model
repositories during the benchmark.

| Public asset | Pin |
| --- | --- |
| [SenseVoice INT8 2024-07-17](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2) | 7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e |
| [Kokoro zh v1.1 INT8](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-multi-lang-v1_1.tar.bz2) | 259c9c8bc906d6078e4e0570421885dabb68b539c2f970fcbb890a58eeaf3e9c |
| [Google FLEURS Mandarin test split](https://huggingface.co/datasets/google/fleurs) | 12 WAV clips and matching reference texts, identified by references.json inside the bundle |

The model archives were checked before extracting. Kokoro's model archive
includes Apache-2.0. Review SenseVoice's applicable model terms separately
from the runtime's license if redistributing it.

The exact transfer artifact is homeview-voice-debian-benchmark-20261122.tar.gz
with 399,515,773 bytes and SHA-256
38d9549b2211161c0ba5cdd3f95cde27e3389ac0690594970a1d9010ce1e5282. Its
unpacked source, models, wheel tree and fixtures use 653 MiB on Fedora.
The package has top-level source, models, runtime and fixtures. Set
PYTHONPATH to the unpacked runtime. Use PYTHONDONTWRITEBYTECODE=1,
OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=2 in the unit. Run the scripts
with /usr/bin/python3 -B from the unpacked directory.

    python3 -B source/benchmark_asr.py sensevoice models/sensevoice fixtures --threads 2
    python3 -B source/benchmark_tts.py models/sensevoice models/kokoro

Fedora CPython 3.11 validation of the packaged wheels and source reproduced
the 9.52% CER. This checks the package's Python ABI and dependencies. It
does not establish compatibility with the Debian VM's CPU flags.

## Debian results

The exact pinned package passed on Debian's CPU-only VM without AVX.
The unit enforced two CPU cores, 2 GiB RAM, zero swap and 32 tasks. It
completed in 80.76 s with no memory-pressure or OOM events. Cgroup peak
memory was 856,473,600 bytes. The temporary unit and files were removed
and the existing service listener snapshot matched afterward.

| Model | Initialization | First request | Warm P50/P95 | Quality |
| --- | ---: | ---: | ---: | --- |
| SenseVoice INT8 | 1.735 s | 1.214 s | 1.056/1.592 s | 31 edits over 315 normalized characters, 9.84% CER on 12 public clips |
| Kokoro zh v1.1 INT8 | 4.175 s | 5.527 s | 7.871/14.599 s | Six valid 24 kHz clips. Back-transcription preserved rooms and numbers and confused ppm with KPM in one voice |

The full SenseVoice run used 0.187× real time, including initialization.
Kokoro used 2.42–2.59× real time for synthesis. These results cover the
limited public and synthetic sample sets. Real-room and human listening
acceptance remains separate.
