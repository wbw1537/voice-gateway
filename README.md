# HomeView Voice Gateway

The gateway is a standalone audio service for the personal Agent and any
authenticated audio client. This repository contains the gateway and
public-sample benchmarks. See the [system architecture](https://github.com/wbw1537/personal-agent/blob/codex/homeview-agent/ARCHITECTURE.md) for
client and proxy ownership, and [homelab operations](https://github.com/wbw1537/My_Server/blob/main/OPERATIONS.md#debian-voice-gateway)
for the installed gateway release and deployment settings.

The client API consists of exactly two authenticated POST routes.

| Endpoint | Contract |
| --- | --- |
| /v1/audio/transcriptions | OpenAI-compatible multipart with file and model. Use homeview-stt or whisper-1. Accepts WAV, WebM, Ogg and MP4 audio. JSON text or plain text, up to 20 seconds. |
| /v1/audio/speech | OpenAI-compatible JSON with input, model and voice. Use homeview-tts or tts-1. Accepts `mp3` (default), `wav`, or `pcm` (24 kHz signed 16-bit little-endian mono). |

The gateway rejects arbitrary model IDs, streaming transcription and prompts.
Set the internal SenseVoice language to zh, auto, yue, en, ja or ko. If a
request carries a language, it must match the configured profile. Voice
aliases map to Kokoro speaker IDs through VOICE_GATEWAY_VOICES. The default
mapping is {"default":3,"female":3,"male":58}. A different established speaker
can be selected without replacing the client API.

## Speech providers and request limits

`VOICE_TTS_PROVIDER` defaults to `kokoro`. Set it to `gemini` for Google AI
Studio or `openrouter` for OpenRouter. With either cloud provider, the gateway
sends speech text and the resolved voice to the configured upstream. Set
`VOICE_CLOUD_TTS_API_KEY_FILE` to the upstream credential file. For local
development, `VOICE_CLOUD_TTS_API_KEY` can supply the key when the file is unset.

| Setting | Gemini default | OpenRouter default |
| --- | --- | --- |
| `VOICE_CLOUD_TTS_MODEL` | `gemini-3.8-flash-lite-tts` | `qwen/qwen-audio-3.0-tts-flash` |
| `VOICE_CLOUD_TTS_VOICE` | `Aoede` | `longanhuan_v3.6` |
| `VOICE_CLOUD_TTS_VOICES` | `{"default":"Aoede","female":"Aoede","male":"Puck"}` | `{"default":"longanhuan_v3.6","female":"longanhuan_v3.6","male":"loongjohn"}` |
| `VOICE_CLOUD_TTS_BASE_URL` | `https://generativelanguage.googleapis.com` | `https://openrouter.ai` |

A custom JSON voice map supplies aliases and can override `default` explicitly.
Cloud requests also accept direct voice names containing 1 to 64 letters,
digits, periods, underscores or hyphens. A base URL override requires HTTPS
or loopback HTTP at `127.0.0.1`. `VOICE_CLOUD_TTS_TIMEOUT_SECONDS` defaults to
12 seconds and is clamped to 1–30 seconds. Kokoro applies the request's `speed`.

Cloud MP3 and PCM responses start once the gateway receives the first upstream
audio. WAV is collected before sending so its header can include the audio
length. `VOICE_TTS_FALLBACK` defaults to `kokoro`. Fallback covers failures
before a streamed response starts and failures while collecting WAV. An
unmapped fallback voice uses Kokoro's `default` alias or its first configured
voice. Set `VOICE_TTS_FALLBACK=none` to receive HTTP 502 for upstream failures
before a response starts.

SenseVoice and Kokoro share one active CPU slot and eight waiting requests.
Cloud speech has four independent active slots and eight waiting requests.
Each queue returns HTTP 429 when full. Disconnects free waiting slots and
close active upstream connections.

## Run locally

Use Python 3.11 and install requirements.txt in a new virtual environment.
Download the pinned public model archives listed in
[DEBIAN_BENCHMARK.md](DEBIAN_BENCHMARK.md), check their SHA-256 and unpack
them outside the Git checkout.

Set VOICE_SENSEVOICE_PATH and VOICE_KOKORO_PATH to the extracted paths.
Set VOICE_GATEWAY_TOKEN_FILE to a file with a dedicated random bearer token
of at least 24 printable characters. VOICE_GATEWAY_TOKEN is also available for
isolated local tests.

    python -m uvicorn gateway:environment_app --factory --host 127.0.0.1 --port 4181 --no-access-log

For an isolated real-model test using the upstream public Mandarin fixture,
start a temporary loopback server and run the two routes.

    python smoke.py /path/to/sensevoice /path/to/kokoro

Run the model-free tests with loopback cloud mocks.

    python -m unittest -v test_gateway

For the ASR comparison, install requirements-benchmark.txt separately. The
scorer consumes a fixture directory with references.json and its associated
audio. No test sample or model is stored in Git.

    python benchmark_asr.py sensevoice /path/to/sensevoice /path/to/fixtures
    python benchmark_asr.py whisper /path/to/faster-whisper-base /path/to/fixtures
    python benchmark_tts.py /path/to/sensevoice /path/to/kokoro

## First provider decision

| Provider | Role | Evidence and tradeoff |
| --- | --- | --- |
| SenseVoice INT8 via sherpa-onnx | First local Mandarin STT candidate | 9.52% character error over twelve public FLEURS Mandarin test clips on Fedora, warm p50/p95 0.548/0.662 s. |
| Faster-Whisper base INT8 | Local comparison and existing regression | 25.40% CER and p50/p95 1.553/1.697 s on the same split and machine. A larger Whisper model would require a separate comparison. |
| Kokoro zh v1.1 INT8 via sherpa-onnx | Local TTS candidate with 100 Mandarin speaker IDs | Real female WAV and male MP3 validated. A short sentence took about 4 s and a ~5.6 s mixed Chinese/English unit sentence took about 11 s. Across three phrases and two voices, warm p50/p95 was 5.762/11.537 s, and combined ASR and TTS peak RSS was about 786 MiB. Human listening and Debian resource measurements are pending. |
| DeepSeek Tools ASR and TTS | First cloud comparison, after voice authorization | Supports Mandarin and Cantonese, two voices, batch STT and streamed TTS output. Native endpoints require an adapter. Published list prices are US$0.116 per hour of ASR and US$0.45 per 10,000 billed TTS characters. A Han character counts twice. |
| Alibaba Qwen ASR + Qwen TTS or CosyVoice | Cloud comparison if voice choice or STT hotwords matter | Choose an available region, ASR tier and same-model TTS speaker. Cherry, Serena and Ethan are example Mandarin voices for Qwen3-TTS-Flash. Native endpoints and response shape need an adapter. |
| OpenAI gpt-4o-mini-transcribe / gpt-4o-transcribe + gpt-4o-mini-tts | OpenAI-format comparison when API access is available | Native request shape and multiple voices. OpenAI documents its TTS voices as optimized for English. Compare on Mandarin before selecting it. |

The WebM upload also returned the expected opening and closing times from the public upstream test clip. The speech route returned valid 24 kHz female WAV and male MP3. Unknown routes, missing authentication, oversized speech and invalid audio were rejected.

The CER results use the same 87.42 seconds of public audio and 315 reference
characters. Both engines used two threads for the primary inference
configuration. NFKC, OpenCC t2s and alphanumeric-only normalization were
applied equally. The first sample was excluded from warm latency. A sample of
twelve is directional evidence. Room acoustics, conversational commands, and
mixed-language critical entities require their own acceptance set.

Use stable aliases externally and select both engines independently inside
the gateway. Gateway credentials and provider credentials have separate
scopes. Keep model names and backend credentials server-side. A microphone
picker belongs in the device or browser. The STT API
reads the submitted recording. Speaker voice choice belongs to the TTS
voice alias. Speaker diarization or speaker verification, if needed, is a
separate input feature.

The gateway does not own the user conversation, scene dispatch, wake word or
playback. The client captures and plays audio. The central Personal Agent
owns the user turn and returns the short speech and Live XML independently.
A same-origin transport in HomeView may continue to protect the client-facing
credential from the browser.

The offline [Debian CPU benchmark](DEBIAN_BENCHMARK.md#debian-results) passed
under CR-20261122-007. SenseVoice measured 9.84% CER and warm P50/P95 of
1.056/1.592 s. Kokoro measured warm P50/P95 of 7.871/14.599 s. SenseVoice
is the first deployment candidate. Compare cloud or another local TTS
backend for interactive playback. Production acceptance still requires
authenticated transport, concurrency checks and a Chinese voice turn
through the Agent.

## Sources

- [Google FLEURS](https://huggingface.co/datasets/google/fleurs)
- [SenseVoice sherpa-onnx releases and model notes](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html)
- [Kokoro voice reference and samples](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html)
- [DeepSeek ASR](https://api-docs.deepseek.com/guides/asr/) and [DeepSeek TTS](https://api-docs.deepseek.com/guides/tts/)
- [Alibaba speech recognition options](https://www.alibabacloud.com/help/en/model-studio/non-realtime-speech-recognition-user-guide) and [Qwen TTS voices](https://www.alibabacloud.com/help/en/model-studio/qwen-tts-voice-list)
- [OpenAI transcription pricing](https://platform.openai.com/pricing) and [OpenAI TTS guidance](https://developers.openai.com/api/docs/guides/text-to-speech)
