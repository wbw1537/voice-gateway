"""Authenticated Voice Gateway with local or cloud STT and local or cloud TTS."""
import asyncio
import base64
import hmac
import http.client
import io
import json
import os
import re
import ssl
import wave
from pathlib import Path
from urllib.parse import urlsplit

import av
import numpy as np
import sherpa_onnx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.formparsers import MultiPartParser

MAX_UPLOAD = 4_194_304
MAX_SAMPLES = 20 * 16_000
PCM_RATE = 24_000
AUDIO_TYPES = {"wav": "audio/wav", "mp3": "audio/mpeg", "pcm": "audio/pcm; rate=24000; channels=1"}
SAFE_VOICE = re.compile(r"[A-Za-z0-9._-]{1,64}")
MultiPartParser.spool_max_size = MAX_UPLOAD + 65_536


def decode_audio(data):
    with av.open(io.BytesIO(data)) as container:
        if not container.streams.audio:
            raise ValueError("No audio stream")
        format_names = set(container.format.name.split(","))
        if not format_names & {"wav", "matroska", "webm", "ogg", "mp4", "m4a"}:
            raise ValueError("Unsupported audio format")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16_000)
        blocks = []
        count = 0
        for frame in container.decode(audio=0):
            for output in resampler.resample(frame):
                count += output.samples
                if count > MAX_SAMPLES:
                    raise ValueError("Audio must be at most 20 seconds")
                blocks.append(output.to_ndarray().ravel())
        for output in resampler.resample(None):
            count += output.samples
            if count > MAX_SAMPLES:
                raise ValueError("Audio must be at most 20 seconds")
            blocks.append(output.to_ndarray().ravel())
    if count == 0:
        raise ValueError("Audio is empty")
    return np.concatenate(blocks)


def pcm_to_wav(pcm, rate):
    if len(pcm) % 2:
        raise ValueError("Incomplete PCM sample")
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)
    return output.getvalue()


def encode_audio(samples, rate, kind):
    normalized = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = np.rint(normalized * 32767).astype("<i2")
    if kind == "wav":
        return pcm_to_wav(pcm.tobytes(), rate)
    if kind == "pcm":
        if rate == PCM_RATE:
            return pcm.tobytes()
        encoder = StreamEncoder("pcm", rate)
        return encoder.encode(pcm.tobytes()) + encoder.encode(None)
    output = io.BytesIO()
    with av.open(output, mode="w", format="mp3") as container:
        stream = container.add_stream("libmp3lame", rate=rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return output.getvalue()


class SpeechRequest(BaseModel):
    model: str
    input: str = Field(min_length=1, max_length=500)
    voice: str
    response_format: str = "mp3"
    speed: float = Field(default=1, ge=0.5, le=2)


class Providers:
    def __init__(self, asr_path, tts_path, language, voices):
        self.language = language
        self.voices = voices
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(asr_path / "model.int8.onnx"), tokens=str(asr_path / "tokens.txt"),
            num_threads=2, language=language, use_itn=True,
        )
        files = {key: str(tts_path / name) for key, name in {
            "model": "model.int8.onnx", "voices": "voices.bin",
            "tokens": "tokens.txt", "data_dir": "espeak-ng-data",
        }.items()}
        files["lexicon"] = ",".join(str(tts_path / name) for name in ("lexicon-us-en.txt", "lexicon-zh.txt"))
        options = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(**files), num_threads=2, provider="cpu",
        ))
        if not options.validate():
            raise ValueError("Check the Kokoro assets")
        self.synthesizer = sherpa_onnx.OfflineTts(options)

    def transcribe(self, recording):
        stream = self.recognizer.create_stream()
        stream.accept_waveform(16_000, decode_audio(recording))
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip()

    def speak(self, model_input, voice, speed, kind):
        result = self.synthesizer.generate(model_input, self.voices[voice], speed)
        if not len(result.samples):
            raise ValueError("Synthesis produced no audio")
        return encode_audio(result.samples, result.sample_rate, kind)


class AdmissionGate:
    def __init__(self, workers, max_waiters=8):
        self.slots = asyncio.Semaphore(workers)
        self.waiters = 0
        self.max_waiters = max_waiters

    async def acquire(self):
        if not self.slots.locked():
            await self.slots.acquire()
            return
        if self.waiters >= self.max_waiters:
            raise HTTPException(429, "Gateway request queue is full")
        self.waiters += 1
        try:
            await self.slots.acquire()
        finally:
            self.waiters -= 1

    def release(self):
        self.slots.release()

    def release_after_worker(self, worker):
        if not worker.cancelled():
            worker.exception()
        self.release()


class CloudTTSError(Exception):
    def __init__(self):
        super().__init__("Cloud speech synthesis failed")


class CloudSTTError(Exception):
    def __init__(self):
        super().__init__("Cloud transcription failed")


STT_PROMPT = (
    "Verbatim ASR. Transcribe the exact spoken Chinese and English words with natural punctuation. "
    "Output ONLY the transcript text with no explanation, prefix, or surrounding quotes."
)


class CloudSTT:
    DEFAULTS = {
        "openrouter": ("https://openrouter.ai", "qwen/qwen3.8-omni-flash"),
    }

    @classmethod
    def from_environment(cls, env):
        provider = env.get("VOICE_STT_PROVIDER", "sensevoice")
        if provider == "sensevoice":
            return None
        if provider not in cls.DEFAULTS:
            raise ValueError("Unknown VOICE_STT_PROVIDER")
        return cls(provider, env)

    def __init__(self, provider, env):
        self.provider = provider
        base_url, model = self.DEFAULTS[provider]
        self.model = env.get("VOICE_CLOUD_STT_MODEL") or model
        self.base = CloudTTS.parse_base_url(env.get("VOICE_CLOUD_STT_BASE_URL") or base_url)
        self.tls = ssl.create_default_context() if self.base.scheme == "https" else None
        self.port = self.base.port or (443 if self.tls else 80)
        try:
            timeout = float(env.get("VOICE_CLOUD_STT_TIMEOUT_SECONDS") or "12.0")
            if timeout != timeout:
                raise ValueError
        except ValueError:
            raise ValueError("Invalid VOICE_CLOUD_STT_TIMEOUT_SECONDS") from None
        self.timeout = min(30.0, max(1.0, timeout))
        self.fallback = env.get("VOICE_STT_FALLBACK", "sensevoice")
        if self.fallback not in {"sensevoice", "none"}:
            raise ValueError("Unknown VOICE_STT_FALLBACK")
        try:
            key_file = env.get("VOICE_CLOUD_STT_API_KEY_FILE") or env.get("VOICE_CLOUD_TTS_API_KEY_FILE")
            key = Path(key_file).read_text(encoding="utf-8").rstrip("\n") if key_file else (
                env.get("VOICE_CLOUD_STT_API_KEY") or env.get("VOICE_CLOUD_TTS_API_KEY", "")
            )
        except (OSError, ValueError):
            raise ValueError("Could not read the cloud STT API key file") from None
        if not key or any(not 33 <= ord(character) <= 126 for character in key):
            raise ValueError("Configure a valid cloud STT API key")
        self.key = key

    def request_parts(self, mp3_bytes):
        prefix = self.base.path.rstrip("/")
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 256,
            "reasoning": {"effort": "none"},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": STT_PROMPT},
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": base64.b64encode(mp3_bytes).decode("ascii"),
                            "format": "mp3",
                        },
                    },
                ],
            }],
        }
        headers = {
            "Authorization": "Bearer " + self.key,
            "Content-Type": "application/json",
            "HTTP-Referer": "https://homeview.local",
            "X-Title": "HomeView Voice Gateway",
        }
        return f"{prefix}/api/v1/chat/completions", headers, payload

    def transcribe(self, recording):
        samples = decode_audio(recording)
        mp3_bytes = encode_audio(samples, 16_000, "mp3")
        path, headers, payload = self.request_parts(mp3_bytes)
        body = json.dumps(payload).encode("utf-8")
        connection = (
            http.client.HTTPSConnection(self.base.hostname, self.port, timeout=self.timeout, context=self.tls)
            if self.tls
            else http.client.HTTPConnection(self.base.hostname, self.port, timeout=self.timeout)
        )
        try:
            connection.request("POST", path, body=body, headers=headers)
            with connection.getresponse() as response:
                raw = response.read(65_536)
                if not 200 <= response.status < 300:
                    raise CloudSTTError()
            data = json.loads(raw.decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                raise CloudSTTError()
            content = choices[0].get("message", {}).get("content")
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            if not isinstance(content, str):
                raise CloudSTTError()
            return content.strip()
        except CloudSTTError:
            raise
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, AttributeError):
            raise CloudSTTError() from None
        finally:
            connection.close()


class CloudTTS:
    DEFAULTS = {
        "gemini": ("https://generativelanguage.googleapis.com", "gemini-3.8-flash-lite-tts", "Aoede", "Puck"),
        "openrouter": ("https://openrouter.ai", "qwen/qwen-audio-3.0-tts-flash", "longanhuan_v3.6", "loongjohn"),
    }

    @classmethod
    def from_environment(cls, env):
        provider = env.get("VOICE_TTS_PROVIDER", "kokoro")
        if provider == "kokoro":
            return None
        if provider not in cls.DEFAULTS:
            raise ValueError("Unknown VOICE_TTS_PROVIDER")
        return cls(provider, env)

    def __init__(self, provider, env):
        self.provider = provider
        base_url, model, female, male = self.DEFAULTS[provider]
        self.model = env.get("VOICE_CLOUD_TTS_MODEL") or model
        if provider == "gemini" and not re.fullmatch(r"[A-Za-z0-9._-]+", self.model):
            raise ValueError("Invalid VOICE_CLOUD_TTS_MODEL")
        self.voices = self.load_voices(env, female, male)
        self.base = self.parse_base_url(env.get("VOICE_CLOUD_TTS_BASE_URL") or base_url)
        self.tls = ssl.create_default_context() if self.base.scheme == "https" else None
        self.port = self.base.port or (443 if self.tls else 80)
        try:
            timeout = float(env.get("VOICE_CLOUD_TTS_TIMEOUT_SECONDS") or "12.0")
            if timeout != timeout:
                raise ValueError
        except ValueError:
            raise ValueError("Invalid VOICE_CLOUD_TTS_TIMEOUT_SECONDS") from None
        self.timeout = min(30.0, max(1.0, timeout))
        self.fallback = env.get("VOICE_TTS_FALLBACK", "kokoro")
        if self.fallback not in {"kokoro", "none"}:
            raise ValueError("Unknown VOICE_TTS_FALLBACK")
        try:
            key_file = env.get("VOICE_CLOUD_TTS_API_KEY_FILE")
            key = Path(key_file).read_text(encoding="utf-8").rstrip("\n") if key_file else env.get(
                "VOICE_CLOUD_TTS_API_KEY", "")
        except (OSError, ValueError):
            raise ValueError("Could not read the cloud TTS API key file") from None
        if not key or any(not 33 <= ord(character) <= 126 for character in key):
            raise ValueError("Configure a valid cloud TTS API key")
        self.key = key

    @staticmethod
    def load_voices(env, female, male):
        default = env.get("VOICE_CLOUD_TTS_VOICE") or female
        if not SAFE_VOICE.fullmatch(default):
            raise ValueError("Invalid VOICE_CLOUD_TTS_VOICE")
        custom = env.get("VOICE_CLOUD_TTS_VOICES")
        if not custom:
            return {"default": default, "female": female, "male": male}
        try:
            voices = json.loads(custom)
        except ValueError:
            raise ValueError("Invalid VOICE_CLOUD_TTS_VOICES") from None
        if not isinstance(voices, dict) or any(
            not alias or not isinstance(name, str) or not SAFE_VOICE.fullmatch(name)
            for alias, name in voices.items()
        ):
            raise ValueError("Invalid VOICE_CLOUD_TTS_VOICES")
        return {"default": default, **voices}

    @staticmethod
    def parse_base_url(value):
        try:
            if any(not 33 <= ord(char) <= 126 or char in "?#\\" for char in value):
                raise ValueError
            base = urlsplit(value)
            if not base.hostname or base.username is not None or base.port == 0:
                raise ValueError
            if base.scheme == "https" or (base.scheme == "http" and base.hostname == "127.0.0.1"):
                return base
        except ValueError:
            pass
        raise ValueError("Invalid VOICE_CLOUD_TTS_BASE_URL")

    def request_parts(self, text, voice, kind):
        prefix = self.base.path.rstrip("/")
        if self.provider == "gemini":
            return f"{prefix}/v1beta/models/{self.model}:streamGenerateContent?alt=sse", {
                "x-goog-api-key": self.key,
            }, {
                "contents": [{"parts": [{"text": text}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
                },
            }
        return f"{prefix}/api/v1/audio/speech", {"Authorization": "Bearer " + self.key}, {
            "model": self.model, "input": text, "voice": voice,
            "response_format": "mp3" if kind == "mp3" else "pcm",
        }


def response_blocks(response):
    while block := response.read1(16_384):
        yield block
    if response.length:
        raise CloudTTSError()


def sse_lines(response):
    pending = bytearray()
    for block in response_blocks(response):
        pending.extend(block)
        start = 0
        while (end := pending.find(b"\n", start)) != -1:
            yield bytes(pending[start:end]).rstrip(b"\r")
            start = end + 1
        del pending[:start]
    if pending:
        yield bytes(pending).rstrip(b"\r")


def gemini_pcm(response):
    for line in sse_lines(response):
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            return
        if not payload:
            continue
        event = json.loads(payload)
        if "error" in event:
            raise CloudTTSError()
        for candidate in event.get("candidates", []):
            for part in candidate.get("content", {}).get("parts", []):
                inline = part.get("inlineData")
                if not inline or not inline.get("data"):
                    continue
                audio = base64.b64decode(inline["data"], validate=True)
                mime, *params = inline["mimeType"].lower().split(";")
                if mime.strip() in {"audio/wav", "audio/x-wav"}:
                    with wave.open(io.BytesIO(audio)) as wav:
                        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                            raise CloudTTSError()
                        rate = wav.getframerate()
                        audio = wav.readframes(wav.getnframes())
                        if len(audio) != 2 * wav.getnframes():
                            raise CloudTTSError()
                elif mime.strip() == "audio/l16":
                    attributes = {key.strip(): value.strip().strip('"') for key, _, value in
                                  (param.partition("=") for param in params)}
                    rate = int(attributes.get("rate", PCM_RATE))
                    if attributes.get("channels", "1") != "1":
                        raise CloudTTSError()
                else:
                    raise CloudTTSError()
                if not 0 < rate < 2**31 or len(audio) % 2:
                    raise CloudTTSError()
                if audio:
                    yield audio, rate


class CloudStream:
    def __init__(self, config, gate, text, voice, kind):
        self.config = config
        self.gate = gate
        self.kind = kind
        self.path, self.headers, body = config.request_parts(text, voice, kind)
        self.headers["Content-Type"] = "application/json"
        self.body = json.dumps(body).encode()
        self.socket = None
        self.connection = None
        self.pending_read = None
        self.chunks = self.read_chunks()

    async def connect(self):
        # Async TCP setup can be cancelled before the blocking HTTP reader starts.
        host, port, timeout = self.config.base.hostname, self.config.port, self.config.timeout
        try:
            async with asyncio.timeout(timeout):
                transport, _ = await asyncio.get_running_loop().create_connection(
                    asyncio.Protocol, host, port,
                )
            try:
                # Keep an independent handle for shutdown, even after HTTPResponse owns
                # the connection or TLS has taken ownership of the reader's socket.
                self.socket = transport.get_extra_info("socket").dup()
                if self.config.tls:
                    self.connection = http.client.HTTPSConnection(host, port, timeout=timeout, context=self.config.tls)
                else:
                    self.connection = http.client.HTTPConnection(host, port, timeout=timeout)
                self.connection.auto_open = False
                self.connection.sock = self.socket.dup()
                self.connection.sock.settimeout(timeout)
            finally:
                transport.close()
        except (OSError, ValueError):
            raise CloudTTSError() from None

    def read_chunks(self):
        connection = self.connection
        try:
            if self.config.tls:
                connection.sock = self.config.tls.wrap_socket(connection.sock, server_hostname=connection.host)
            connection.request("POST", self.path, body=self.body, headers=self.headers)
            with connection.getresponse() as response:
                if not 200 <= response.status < 300:
                    raise CloudTTSError()
                if self.config.provider == "gemini":
                    yield from gemini_pcm(response)
                else:
                    for block in response_blocks(response):
                        yield block, PCM_RATE
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, AttributeError,
                EOFError, wave.Error, OverflowError):
            raise CloudTTSError() from None

    async def read(self):
        if self.connection is None:
            await self.connect()
        self.pending_read = asyncio.create_task(asyncio.to_thread(next, self.chunks, None))
        return await asyncio.shield(self.pending_read)

    async def close(self):
        if self.socket is not None:
            try:
                self.socket.shutdown(2)  # SHUT_RDWR interrupts the blocking reader.
            except OSError:
                pass
            finally:
                self.socket.close()
        await asyncio.shield(self.finish())

    async def finish(self):
        try:
            if self.pending_read is not None:
                await self.pending_read
        except CloudTTSError:
            pass
        finally:
            try:
                self.chunks.close()
                if self.connection is not None:
                    self.connection.close()
            finally:
                self.gate.release()


class StreamEncoder:
    def __init__(self, kind, rate):
        self.rate = rate
        self.codec = None
        self.resampler = None
        if kind == "mp3":
            self.codec = av.CodecContext.create("libmp3lame", "w")
            self.codec.sample_rate = PCM_RATE
            self.codec.format = "s16p"
            self.codec.layout = "mono"
            self.resampler = av.AudioResampler(format="s16p", layout="mono", rate=PCM_RATE)
        elif rate != PCM_RATE:
            self.resampler = av.AudioResampler(format="s16", layout="mono", rate=PCM_RATE)

    def encode(self, audio):
        if self.resampler is None:
            return audio or b""
        frame = None
        if audio is not None:
            pcm = np.frombuffer(audio, dtype="<i2").astype(np.int16, copy=False).reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
            frame.sample_rate = self.rate
        frames = self.resampler.resample(frame)
        if self.codec is None:
            return b"".join(item.to_ndarray().astype("<i2", copy=False).tobytes() for item in frames)
        packets = [bytes(packet) for item in frames for packet in self.codec.encode(item)]
        if frame is None:
            packets.extend(bytes(packet) for packet in self.codec.encode(None))
        return b"".join(packets)


async def stream_audio(upstream, rate, first_audio, encoder):
    try:
        if first_audio:
            yield first_audio
        while chunk := await upstream.read():
            pcm, chunk_rate = chunk
            if chunk_rate != rate:
                raise CloudTTSError()
            audio = encoder.encode(pcm) if encoder else pcm
            if audio:
                yield audio
        if encoder:
            audio = encoder.encode(None)
            if audio:
                yield audio
    except (ValueError, av.error.FFmpegError):
        raise CloudTTSError() from None


class CloudStreamingResponse(StreamingResponse):
    def __init__(self, upstream, content, media_type):
        super().__init__(content, media_type=media_type)
        self.upstream = upstream

    async def __call__(self, scope, receive, send):
        try:
            # GatewayBoundary owns disconnect detection for the whole request.
            await self.stream_response(send)
        except OSError:
            return  # The downstream socket closed during a send.
        finally:
            await self.upstream.close()


class GatewayBoundary:
    def __init__(self, app, token):
        self.app = app
        self.authorization = ("Bearer " + token).encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limits = {"/v1/audio/transcriptions": MAX_UPLOAD + 65_536, "/v1/audio/speech": 16_384}

        async def reject(status, message):
            response = JSONResponse({"error": {"message": message}}, status_code=status,
                                    headers={"Cache-Control": "no-store"})
            await response(scope, receive, send)

        limit = limits.get(scope["path"])
        if not limit or scope["method"] != "POST":
            await reject(404, "Unknown route")
            return
        headers = dict(scope["headers"])
        if not hmac.compare_digest(headers.get(b"authorization", b""), self.authorization):
            await reject(401, "Unauthorized")
            return
        buffered = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(buffered) + len(chunk) > limit:
                await reject(413, "Upload too large")
                return
            buffered.extend(chunk)
            if not message.get("more_body"):
                break

        pending_body = bytes(buffered)
        buffered.clear()
        disconnected = asyncio.Event()
        response_complete = False

        async def watch_disconnect():
            while (await receive())["type"] != "http.disconnect":
                pass
            disconnected.set()

        async def read_buffered():
            nonlocal pending_body
            if pending_body is None:
                await disconnected.wait()
                return {"type": "http.disconnect"}
            body = pending_body
            pending_body = None
            return {"type": "http.request", "body": body, "more_body": False}

        async def send_no_store(message):
            nonlocal response_complete
            if disconnected.is_set():
                return
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), (b"cache-control", b"no-store")]
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                response_complete = True

        watcher = asyncio.create_task(watch_disconnect())
        application = asyncio.create_task(self.app(scope, read_buffered, send_no_store))
        try:
            done, _ = await asyncio.wait((application, watcher), return_when=asyncio.FIRST_COMPLETED)
            # ASGI servers may report a disconnect after the final body was sent.
            if watcher in done and not response_complete:
                await watcher
            else:
                await application
        finally:
            for task in (watcher, application):
                if not task.done():
                    task.cancel()
            await asyncio.gather(watcher, application, return_exceptions=True)


async def ensure_connected(request):
    if await request.is_disconnected():
        raise asyncio.CancelledError


def create_app(providers, token, cloud=None, cloud_stt=None):
    if len(token) < 24 or any(not 33 <= ord(character) <= 126 for character in token):
        raise ValueError("Configure a dedicated Gateway token of at least 24 characters")
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    local_gate = AdmissionGate(1)
    cloud_gate = AdmissionGate(4)

    @app.exception_handler(HTTPException)
    async def api_error(_request, error):
        return JSONResponse({"error": {"message": str(error.detail), "type": "invalid_request_error"}},
                            status_code=error.status_code)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _error):
        return JSONResponse({"error": {"message": "Invalid request fields", "type": "invalid_request_error"}},
                            status_code=400)

    app.add_middleware(GatewayBoundary, token=token)

    async def infer(request, operation, *parameters):
        await local_gate.acquire()
        try:
            await ensure_connected(request)
            worker = asyncio.create_task(run_in_threadpool(operation, *parameters))
        except BaseException:
            local_gate.release()
            raise
        # An already-running model call keeps its slot until the CPU is free.
        worker.add_done_callback(local_gate.release_after_worker)
        try:
            return await asyncio.shield(worker)
        except (ValueError, av.error.FFmpegError):
            raise HTTPException(422, "Audio or synthesis could not be processed") from None

    async def cloud_speech(request, speech, voice):
        await cloud_gate.acquire()
        upstream = None
        streaming = False
        kind = speech.response_format
        try:
            await ensure_connected(request)
            upstream = CloudStream(cloud, cloud_gate, speech.input, voice, kind)
            first = await upstream.read()
            if first is None:
                raise CloudTTSError()
            audio, rate = first
            if kind == "wav":
                pcm = bytearray(audio)
                while chunk := await upstream.read():
                    audio, chunk_rate = chunk
                    if chunk_rate != rate:
                        raise CloudTTSError()
                    pcm.extend(audio)
                return Response(pcm_to_wav(pcm, rate), media_type=AUDIO_TYPES[kind])
            encoder = None
            if cloud.provider == "gemini":
                encoder = StreamEncoder(kind, rate)
                audio = encoder.encode(audio)
            response = CloudStreamingResponse(upstream, stream_audio(upstream, rate, audio, encoder), AUDIO_TYPES[kind])
            streaming = True
            return response
        except (CloudTTSError, ValueError, av.error.FFmpegError):
            if cloud.fallback == "none":
                raise HTTPException(502, "Cloud speech synthesis failed") from None
            return None
        finally:
            if upstream is None:
                cloud_gate.release()
            elif not streaming:
                await upstream.close()

    async def cloud_transcribe(request, recording):
        await cloud_gate.acquire()
        try:
            await ensure_connected(request)
            worker = asyncio.create_task(run_in_threadpool(cloud_stt.transcribe, recording))
        except BaseException:
            cloud_gate.release()
            raise
        worker.add_done_callback(cloud_gate.release_after_worker)
        try:
            return await asyncio.shield(worker)
        except (ValueError, av.error.FFmpegError):
            raise HTTPException(422, "Audio or synthesis could not be processed") from None
        except CloudSTTError:
            if cloud_stt.fallback == "none":
                raise HTTPException(502, "Cloud transcription failed") from None
            return None

    @app.post("/v1/audio/transcriptions")
    async def transcribe(request: Request, file: UploadFile = File(...), model: str = Form(...),
                         response_format: str = Form("json"), language: str | None = Form(None),
                         stream: bool = Form(False), prompt: str | None = Form(None)):
        if model not in {"homeview-stt", "whisper-1"} or response_format not in {"json", "text"}:
            raise HTTPException(400, "Unsupported transcription model or response format")
        if language not in {None, providers.language}:
            raise HTTPException(400, "Unsupported language")
        if stream or prompt:
            raise HTTPException(400, "Streaming and prompt are unsupported by this profile")
        recording = await file.read(MAX_UPLOAD + 1)
        if len(recording) > MAX_UPLOAD:
            raise HTTPException(413, "Audio upload too large")
        transcript = None
        if cloud_stt is not None:
            transcript = await cloud_transcribe(request, recording)
        if transcript is None:
            transcript = await infer(request, providers.transcribe, recording)
        if response_format == "text":
            return Response(transcript, media_type="text/plain")
        return {"text": transcript}

    @app.post("/v1/audio/speech")
    async def speak(request: Request, speech: SpeechRequest):
        voice = speech.voice
        if speech.model not in {"homeview-tts", "tts-1"}:
            raise HTTPException(400, "Unknown speech model or voice")
        kind = speech.response_format
        if kind not in AUDIO_TYPES or not speech.input.strip():
            raise HTTPException(400, "Unsupported response format or missing input")
        if cloud is None:
            if voice not in providers.voices:
                raise HTTPException(400, "Unknown speech model or voice")
        else:
            cloud_voice = cloud.voices.get(voice, voice)
            if not SAFE_VOICE.fullmatch(cloud_voice):
                raise HTTPException(400, "Unknown speech model or voice")
            response = await cloud_speech(request, speech, cloud_voice)
            if response is not None:
                return response
            if voice not in providers.voices:
                voice = "default" if "default" in providers.voices else next(iter(providers.voices))
        audio = await infer(request, providers.speak, speech.input, voice, speech.speed, kind)
        return Response(audio, media_type=AUDIO_TYPES[kind])

    return app


def environment_app():
    cloud = CloudTTS.from_environment(os.environ)
    cloud_stt = CloudSTT.from_environment(os.environ)
    voice_map = json.loads(os.environ.get("VOICE_GATEWAY_VOICES", '{"default":3,"female":3,"male":58}'))
    if not isinstance(voice_map, dict) or not voice_map or any(type(index) is not int or index not in range(103)
                                                            for index in voice_map.values()):
        raise ValueError("Configure named Kokoro aliases with speaker IDs from 0 to 102")
    language = os.environ.get("VOICE_GATEWAY_LANGUAGE", "zh")
    if language not in {"auto", "zh", "yue", "en", "ja", "ko"}:
        raise ValueError("Unknown SenseVoice language")
    providers = Providers(Path(os.environ["VOICE_SENSEVOICE_PATH"]), Path(os.environ["VOICE_KOKORO_PATH"]),
                          language, voice_map)
    token_file = os.environ.get("VOICE_GATEWAY_TOKEN_FILE")
    token = Path(token_file).read_text().rstrip("\n") if token_file else os.environ["VOICE_GATEWAY_TOKEN"]
    return create_app(providers, token, cloud=cloud, cloud_stt=cloud_stt)
