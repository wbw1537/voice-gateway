"""Model-free gateway tests with real loopback HTTP upstreams."""
import asyncio
import base64
import hmac
import io
import json
import queue
import socket
import tempfile
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import av
import numpy as np

from gateway import MAX_UPLOAD, AdmissionGate, CloudSTT, CloudTTS, CloudTTSError, create_app, encode_audio, pcm_to_wav
from smoke import multipart


TOKEN = "test-gateway-token-for-loopback"
API_KEY = "test-cloud-key-for-loopback"
RATE = 24_000
SAMPLES = np.sin(np.arange(RATE // 2) * (2 * np.pi * 440 / RATE)) * 0.2
PCM = encode_audio(SAMPLES, RATE, "pcm")


def audio_event(audio=PCM, mime="audio/l16; rate=24000; channels=1"):
    inline = {"mimeType": mime, "data": base64.b64encode(audio).decode()}
    payload = {"candidates": [{"content": {"parts": [{"text": "metadata"}, {"inlineData": inline}]}}]}
    return b"data: " + json.dumps(payload).encode() + b"\r\n\r\n"


class UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def do_POST(self):
        self.request_body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.put((self.path, dict(self.headers), self.request_body))
        try:
            self.server.respond(self)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def start_chunks(self, *, close=False):
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        if close:
            self.send_header("Connection", "close")
        self.end_headers()

    def chunk(self, data):
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def fixed(self, status, data):
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def wait_for_peer_close(self, closed):
        self.connection.settimeout(4)
        try:
            if self.connection.recv(1) == b"":
                closed.set()
        except ConnectionResetError:
            closed.set()
        except TimeoutError:
            pass
        self.close_connection = True


class MockUpstream(ThreadingHTTPServer):
    def __init__(self, respond):
        super().__init__(("127.0.0.1", 0), UpstreamHandler)
        self.requests = queue.Queue()
        self.respond = respond
        self.url = f"http://127.0.0.1:{self.server_port}"

    def __enter__(self):
        self.worker = threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *_args):
        self.shutdown()
        self.server_close()
        self.worker.join()


class FakeProviders:
    language = "zh"
    voices = {"default": 3, "female": 3, "male": 58}

    def __init__(self):
        self.calls = queue.Queue()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def transcribe(self, recording):
        self.calls.put(("stt", recording))
        self.entered.set()
        if not self.release.wait(5):
            raise ValueError("Test transcription timed out")
        return "transcribed"

    def speak(self, text, voice, speed, kind):
        self.calls.put(("tts", voice, speed, kind))
        self.entered.set()
        if not self.release.wait(5):
            raise ValueError("Test synthesis timed out")
        return encode_audio(SAMPLES, RATE, kind)


class Exchange:
    def __init__(self, app, path, body, content_type, *, authenticated=True, method="POST"):
        self.incoming = asyncio.Queue()
        self.incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})
        self.messages = []
        self.audio_sent = asyncio.Event()
        headers = [(b"content-type", content_type.encode()), (b"content-length", str(len(body)).encode())]
        if authenticated:
            headers.append((b"authorization", ("Bearer " + TOKEN).encode()))
        self.task = asyncio.create_task(app({
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
            "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
            "query_string": b"", "headers": headers, "client": ("127.0.0.1", 0), "server": ("127.0.0.1", 0),
        }, self.incoming.get, self.send))

    async def send(self, message):
        self.messages.append(message)
        if message["type"] == "http.response.body":
            if message.get("body"):
                self.audio_sent.set()
            if not message.get("more_body"):
                self.disconnect()

    def disconnect(self):
        self.incoming.put_nowait({"type": "http.disconnect"})

    async def finish(self):
        await asyncio.wait_for(self.task, 4)
        return self

    @property
    def status(self):
        return next((message["status"] for message in self.messages if message["type"] == "http.response.start"), None)

    @property
    def headers(self):
        return next(dict(message["headers"]) for message in self.messages if message["type"] == "http.response.start")

    @property
    def body(self):
        return b"".join(message.get("body", b"") for message in self.messages if message["type"] == "http.response.body")


def speech(app, kind="mp3", voice="default", *, text="Say hello", speed=1):
    body = json.dumps({"model": "tts-1", "input": text, "voice": voice, "response_format": kind, "speed": speed})
    return Exchange(app, "/v1/audio/speech", body.encode(), "application/json")


def transcription(app, audio=b"recording"):
    body, boundary = multipart(audio)
    return Exchange(app, "/v1/audio/transcriptions", body, "multipart/form-data; boundary=" + boundary)


async def wait_until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.005)


def settings(base, provider="gemini", **overrides):
    return CloudTTS.from_environment({
        "VOICE_TTS_PROVIDER": provider, "VOICE_CLOUD_TTS_BASE_URL": base,
        "VOICE_CLOUD_TTS_API_KEY": API_KEY, "VOICE_CLOUD_TTS_TIMEOUT_SECONDS": "10", **overrides,
    })


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.providers = FakeProviders()
        self.addCleanup(self.providers.release.set)
        self.gates = {}

    def app(self, cloud=None, cloud_stt=None):
        def tracked_gate(workers):
            gate = AdmissionGate(workers)
            self.gates[workers] = gate
            return gate

        with patch("gateway.AdmissionGate", side_effect=tracked_gate):
            return create_app(self.providers, TOKEN, cloud=cloud, cloud_stt=cloud_stt)

    def upstream(self, respond):
        return self.enterContext(MockUpstream(respond))

    def check_mp3(self, audio):
        with av.open(io.BytesIO(audio)) as container:
            stream = container.streams.audio[0]
            self.assertEqual((stream.rate, stream.channels), (RATE, 1))
            self.assertGreater(sum(frame.samples for frame in container.decode(audio=0)), 0)

    def check_wav(self, audio, pcm, rate=RATE):
        with wave.open(io.BytesIO(audio)) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()), (rate, 1, 2))
            self.assertEqual(wav.getnframes(), len(pcm) // 2)
            self.assertEqual(wav.readframes(wav.getnframes()), pcm)
        self.assertEqual(int.from_bytes(audio[4:8], "little"), len(audio) - 8)

    async def test_gemini_streams_mp3_and_pcm_before_upstream_finishes(self):
        for kind in ("mp3", "pcm"):
            with self.subTest(kind=kind):
                release = threading.Event()
                release_first = threading.Event()
                request_received = threading.Event()

                def respond(handler):
                    request_received.set()
                    if not release_first.wait(3):
                        return
                    handler.start_chunks()
                    event = audio_event()
                    handler.chunk(event[:11])
                    handler.chunk(event[11:])
                    if release.wait(3):
                        handler.chunk(audio_event())
                        handler.chunk(b"data: [DONE]\n\n")
                        handler.chunk(b"")

                with MockUpstream(respond) as upstream:
                    exchange = speech(self.app(settings(upstream.url)), kind, "male")
                    try:
                        await wait_until(request_received.is_set)
                        self.assertIsNone(exchange.status)
                        release_first.set()
                        await asyncio.wait_for(exchange.audio_sent.wait(), 3)
                        self.assertEqual(exchange.status, 200)
                        self.assertFalse(exchange.task.done())
                    finally:
                        release_first.set()
                        release.set()
                    await exchange.finish()
                    path, headers, body = upstream.requests.get_nowait()
                    self.assertEqual(urlsplit(path).path, "/v1beta/models/gemini-3.8-flash-lite-tts:streamGenerateContent")
                    self.assertEqual(urlsplit(path).query, "alt=sse")
                    self.assertTrue(hmac.compare_digest(headers.get("x-goog-api-key", ""), API_KEY))
                    self.assertNotIn("Authorization", headers)
                    self.assertEqual(body, {
                        "contents": [{"parts": [{"text": "Say hello"}]}],
                        "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Puck"}},
                        }},
                    })
                    self.assertEqual(exchange.headers[b"cache-control"], b"no-store")
                    if kind == "mp3":
                        self.assertEqual(exchange.headers[b"content-type"], b"audio/mpeg")
                        self.check_mp3(exchange.body)
                    else:
                        self.assertEqual(exchange.headers[b"content-type"], b"audio/pcm; rate=24000; channels=1")
                        self.assertEqual(exchange.body, PCM * 2)
        self.assertTrue(self.providers.calls.empty())

    async def test_gemini_wav_wraps_pcm_and_extracts_upstream_wav(self):
        data = audio_event() + audio_event(pcm_to_wav(PCM, RATE), "audio/wav")
        upstream = self.upstream(lambda handler: handler.fixed(200, data))
        exchange = await speech(self.app(settings(upstream.url)), "wav", "Aoede-v2").finish()
        self.assertEqual(exchange.status, 200)
        self.assertEqual(exchange.headers[b"content-type"], b"audio/wav")
        self.check_wav(exchange.body, PCM * 2)
        _, _, body = upstream.requests.get_nowait()
        voice = body["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"]
        self.assertEqual(voice, "Aoede-v2")

    async def test_gemini_mime_rate_is_preserved_in_wav_and_resampled_for_pcm(self):
        event = audio_event(PCM, "audio/l16; rate=16000; channels=1")
        upstream = self.upstream(lambda handler: handler.fixed(200, event))
        app = self.app(settings(upstream.url))
        wav_response = await speech(app, "wav").finish()
        self.assertEqual(wav_response.status, 200)
        self.check_wav(wav_response.body, PCM, 16_000)
        pcm_response = await speech(app, "pcm").finish()
        self.assertEqual(pcm_response.status, 200)
        self.assertEqual(len(pcm_response.body), len(PCM) * 3 // 2)

    async def test_openrouter_mp3_passthrough_and_pcm_outputs(self):
        mp3 = encode_audio(SAMPLES, RATE, "mp3")

        def respond(handler):
            handler.start_chunks()
            data = mp3 if handler.request_body["response_format"] == "mp3" else PCM
            handler.chunk(data[:101])
            handler.chunk(data[101:])
            handler.chunk(b"")

        upstream = self.upstream(respond)
        app = self.app(settings(upstream.url, "openrouter"))
        for kind in ("mp3", "wav", "pcm"):
            with self.subTest(kind=kind):
                response = await speech(app, kind).finish()
                self.assertEqual(response.status, 200)
                path, headers, body = upstream.requests.get_nowait()
                self.assertEqual(path, "/api/v1/audio/speech")
                self.assertTrue(hmac.compare_digest(headers.get("Authorization", ""), "Bearer " + API_KEY))
                self.assertNotIn("x-goog-api-key", headers)
                self.assertEqual(body, {"model": "qwen/qwen-audio-3.0-tts-flash", "input": "Say hello",
                                        "voice": "longanhuan_v3.6", "response_format": "mp3" if kind == "mp3" else "pcm"})
                if kind == "mp3":
                    self.assertEqual(response.body, mp3)
                    self.check_mp3(response.body)
                elif kind == "wav":
                    self.check_wav(response.body, PCM)
                else:
                    self.assertEqual(response.body, PCM)
        self.assertTrue(self.providers.calls.empty())

    async def test_cloud_failure_falls_back_on_http_errors_refused_and_empty_stream(self):
        errors = [(500, API_KEY.encode(), "mp3"), (429, API_KEY.encode(), "pcm"),
                  (200, b": keepalive\n\ndata: [DONE]\n\n", "pcm")]
        for status, data, kind in errors:
            with self.subTest(status=status):
                upstream = self.upstream(lambda handler: handler.fixed(status, data))
                app = self.app(settings(upstream.url))
                response = await speech(app, kind, "Direct-Voice", speed=1.5).finish()
                self.assertEqual(response.status, 200)
                if kind == "mp3":
                    self.check_mp3(response.body)
                else:
                    self.assertEqual(response.body, PCM)
                self.assertEqual(self.providers.calls.get_nowait(), ("tts", "default", 1.5, kind))
        with socket.socket() as refused:
            refused.bind(("127.0.0.1", 0))
            app = self.app(settings(f"http://127.0.0.1:{refused.getsockname()[1]}"))
            self.providers.voices = {"female": 3, "male": 58}
            response = await speech(app, "wav", "Direct-Voice").finish()
            self.assertEqual(response.status, 200)
            self.check_wav(response.body, PCM)
            self.assertEqual(self.providers.calls.get_nowait(), ("tts", "female", 1.0, "wav"))

    async def test_no_fallback_returns_sanitized_502(self):
        upstream = self.upstream(lambda handler: handler.fixed(500, API_KEY.encode()))
        app = self.app(settings(upstream.url, VOICE_TTS_FALLBACK="none"))
        response = await speech(app).finish()
        self.assertEqual(response.status, 502)
        self.assertEqual(response.headers[b"cache-control"], b"no-store")
        self.assertTrue(API_KEY.encode() not in response.body)
        self.assertEqual(json.loads(response.body)["error"]["message"], "Cloud speech synthesis failed")
        self.assertTrue(self.providers.calls.empty())

    async def test_wav_can_fall_back_after_first_chunk_but_streaming_pcm_cannot(self):
        upstream = self.upstream(lambda handler: handler.fixed(200, audio_event() + b'data: {"error": {}}\n\n'))
        app = self.app(settings(upstream.url))
        wav_response = await speech(app, "wav", "male").finish()
        self.assertEqual(wav_response.status, 200)
        self.check_wav(wav_response.body, PCM)
        self.assertEqual(self.providers.calls.get_nowait(), ("tts", "male", 1.0, "wav"))
        streamed = speech(app, "pcm")
        with self.assertRaises(CloudTTSError):
            await streamed.finish()
        self.assertEqual(streamed.status, 200)
        self.assertEqual(streamed.body, PCM)
        self.assertTrue(self.providers.calls.empty())

    async def test_local_queue_accepts_eight_waiters_and_rejects_overflow(self):
        app = self.app()
        self.providers.release.clear()
        active = transcription(app)
        try:
            await wait_until(self.providers.entered.is_set)
            queued = [speech(app, "pcm") if index % 2 else transcription(app) for index in range(8)]
            await wait_until(lambda: self.gates[1].waiters == 8)
            self.assertEqual((await transcription(app).finish()).status, 429)
            self.assertEqual(self.providers.calls.qsize(), 1)
        finally:
            self.providers.release.set()
        results = await asyncio.gather(*(exchange.finish() for exchange in [active, *queued]))
        self.assertEqual([result.status for result in results], [200] * 9)
        self.assertEqual(self.providers.calls.qsize(), 9)
        self.assertEqual(results[2].body, PCM)

    async def test_cloud_queue_is_independent_and_rejects_only_after_eight_waiters(self):
        release = threading.Event()

        def respond(handler):
            if release.wait(4):
                handler.fixed(200, audio_event())

        upstream = self.upstream(respond)
        app = self.app(settings(upstream.url))
        active = [speech(app, "pcm") for _ in range(4)]
        try:
            await wait_until(lambda: upstream.requests.qsize() == 4)
            queued = [speech(app, "pcm") for _ in range(8)]
            await wait_until(lambda: self.gates[4].waiters == 8)
            self.assertEqual(upstream.requests.qsize(), 4)
            self.assertEqual((await speech(app, "pcm").finish()).status, 429)
            stt = await transcription(app).finish()
            self.assertEqual(stt.status, 200)
            self.assertEqual(json.loads(stt.body), {"text": "transcribed"})
            self.assertTrue(all(exchange.status is None for exchange in active))
        finally:
            release.set()
        responses = await asyncio.gather(*(exchange.finish() for exchange in [*active, *queued]))
        self.assertEqual([response.status for response in responses], [200] * 12)
        self.assertEqual(upstream.requests.qsize(), 12)

    async def test_disconnected_local_waiter_does_not_run_and_caller_cancel_keeps_cpu_slot(self):
        app = self.app()
        self.providers.release.clear()
        active = transcription(app, b"active")
        try:
            await wait_until(self.providers.entered.is_set)
            abandoned = transcription(app, b"abandoned")
            surviving = transcription(app, b"surviving")
            await wait_until(lambda: self.gates[1].waiters == 2)
            abandoned.disconnect()
            await abandoned.finish()
            self.assertIsNone(abandoned.status)
            active.task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await active.finish()
            self.assertEqual(self.gates[1].waiters, 1)
            self.assertEqual(self.providers.calls.qsize(), 1)
        finally:
            self.providers.release.set()
        self.assertEqual((await surviving.finish()).status, 200)
        self.assertEqual(self.providers.calls.get_nowait(), ("stt", b"active"))
        self.assertEqual(self.providers.calls.get_nowait(), ("stt", b"surviving"))
        self.assertTrue(self.providers.calls.empty())

    async def test_disconnected_cloud_waiter_never_connects(self):
        release = threading.Event()

        def respond(handler):
            if release.wait(4):
                handler.fixed(200, audio_event())

        upstream = self.upstream(respond)
        app = self.app(settings(upstream.url))
        active = [speech(app, "pcm") for _ in range(4)]
        try:
            await wait_until(lambda: upstream.requests.qsize() == 4)
            queued = speech(app, "pcm")
            await wait_until(lambda: self.gates[4].waiters == 1)
            queued.disconnect()
            await queued.finish()
            self.assertIsNone(queued.status)
            self.assertEqual(self.gates[4].waiters, 0)
        finally:
            release.set()
        await asyncio.gather(*(exchange.finish() for exchange in active))
        self.assertEqual(upstream.requests.qsize(), 4)

    async def test_disconnect_and_caller_cancellation_close_upstream(self):
        for started, cancel_task in ((False, False), (True, False), (True, True)):
            with self.subTest(started=started, cancel_task=cancel_task):
                closed = threading.Event()

                def respond(handler):
                    if started:
                        handler.start_chunks(close=True)
                        handler.chunk(audio_event())
                    handler.wait_for_peer_close(closed)

                with MockUpstream(respond) as upstream:
                    app = self.app(settings(upstream.url))
                    exchange = speech(app, "pcm")
                    await wait_until(lambda: upstream.requests.qsize() == 1)
                    if started:
                        await asyncio.wait_for(exchange.audio_sent.wait(), 3)
                        self.assertEqual(exchange.status, 200)
                    else:
                        self.assertIsNone(exchange.status)
                    if cancel_task:
                        exchange.task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await asyncio.wait_for(exchange.finish(), 1)
                    else:
                        exchange.disconnect()
                        await asyncio.wait_for(exchange.finish(), 1)
                    await wait_until(closed.is_set)
                    async with asyncio.timeout(1):
                        for _ in range(4):
                            await self.gates[4].acquire()
                    for _ in range(4):
                        self.gates[4].release()
                    self.assertTrue(self.providers.calls.empty())

    async def test_auth_routes_size_and_validation(self):
        app = self.app()
        route = "/v1/audio/speech"
        for path, method, body, authenticated, status in (
            (route, "POST", b"{}", False, 401),
            ("/docs", "GET", b"", False, 404),
            (route, "GET", b"", True, 404),
            (route, "POST", b"x" * 16_385, True, 413),
            ("/v1/audio/transcriptions", "POST", b"x" * (MAX_UPLOAD + 65_537), True, 413),
            (route, "POST", b"{}", True, 400),
        ):
            with self.subTest(status=status, path=path):
                response = await Exchange(app, path, body, "application/json", authenticated=authenticated,
                                          method=method).finish()
                self.assertEqual(response.status, status)
                self.assertEqual(response.headers[b"cache-control"], b"no-store")
                self.assertTrue(TOKEN.encode() not in response.body)
        self.assertTrue(self.providers.calls.empty())
        self.assertEqual((await speech(app, voice="unmapped").finish()).status, 400)
        upstream = self.upstream(lambda handler: handler.fixed(200, audio_event()))
        cloud_app = self.app(settings(upstream.url))
        self.assertEqual((await speech(cloud_app, voice="unsafe voice/").finish()).status, 400)
        self.assertTrue(upstream.requests.empty())

    async def test_cloud_stt_openrouter_success_fallback_and_validation(self):
        wav_audio = pcm_to_wav(PCM, RATE)

        # 1. Success path with MP3 payload and reasoning=none
        upstream = self.upstream(lambda handler: handler.fixed(
            200,
            json.dumps({"choices": [{"message": {"content": "请问什么是 purchase order？"}}]}).encode(),
        ))
        stt_cfg = CloudSTT.from_environment({
            "VOICE_STT_PROVIDER": "openrouter",
            "VOICE_CLOUD_STT_BASE_URL": upstream.url,
            "VOICE_CLOUD_STT_API_KEY": API_KEY,
        })
        app = self.app(cloud_stt=stt_cfg)
        response = await transcription(app, wav_audio).finish()
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.body), {"text": "请问什么是 purchase order？"})
        self.assertTrue(self.providers.calls.empty())
        req_path, req_headers, req_body = upstream.requests.get(timeout=1)
        self.assertEqual(req_path, "/api/v1/chat/completions")
        self.assertEqual(req_headers["Authorization"], "Bearer " + API_KEY)
        self.assertEqual(req_body["model"], "qwen/qwen3.8-omni-flash")
        self.assertEqual(req_body["reasoning"], {"effort": "none"})
        audio_part = req_body["messages"][0]["content"][1]["input_audio"]
        self.assertEqual(audio_part["format"], "mp3")
        self.assertGreater(len(base64.b64decode(audio_part["data"])), 100)

        # 2. Invalid audio returns 422 without hitting upstream or local provider
        bad_resp = await transcription(app, b"not-a-wav").finish()
        self.assertEqual(bad_resp.status, 422)
        self.assertTrue(upstream.requests.empty())
        self.assertTrue(self.providers.calls.empty())

        # 3. Upstream failure falls back to local SenseVoice
        failing = self.upstream(lambda handler: handler.fixed(503, b'{"error":"busy"}'))
        fallback_cfg = CloudSTT.from_environment({
            "VOICE_STT_PROVIDER": "openrouter",
            "VOICE_CLOUD_STT_BASE_URL": failing.url,
            "VOICE_CLOUD_STT_API_KEY": API_KEY,
            "VOICE_STT_FALLBACK": "sensevoice",
        })
        fb_resp = await transcription(self.app(cloud_stt=fallback_cfg), wav_audio).finish()
        self.assertEqual(fb_resp.status, 200)
        self.assertEqual(json.loads(fb_resp.body), {"text": "transcribed"})
        self.assertEqual(self.providers.calls.get(timeout=1)[0], "stt")

        # 4. Upstream failure with fallback=none returns 502
        strict_cfg = CloudSTT.from_environment({
            "VOICE_STT_PROVIDER": "openrouter",
            "VOICE_CLOUD_STT_BASE_URL": failing.url,
            "VOICE_CLOUD_STT_API_KEY": API_KEY,
            "VOICE_STT_FALLBACK": "none",
        })
        strict_resp = await transcription(self.app(cloud_stt=strict_cfg), wav_audio).finish()
        self.assertEqual(strict_resp.status, 502)


class CloudConfigurationTests(unittest.TestCase):
    def test_defaults_and_timeout_bounds(self):
        self.assertIsNone(CloudTTS.from_environment({}))
        self.assertIsNone(CloudTTS.from_environment({"VOICE_TTS_PROVIDER": "kokoro"}))
        for provider, host, model, voices in (
            ("gemini", "generativelanguage.googleapis.com", "gemini-3.8-flash-lite-tts",
             {"default": "Aoede", "female": "Aoede", "male": "Puck"}),
            ("openrouter", "openrouter.ai", "qwen/qwen-audio-3.0-tts-flash",
             {"default": "longanhuan_v3.6", "female": "longanhuan_v3.6", "male": "loongjohn"}),
        ):
            config = CloudTTS.from_environment({"VOICE_TTS_PROVIDER": provider, "VOICE_CLOUD_TTS_API_KEY": API_KEY})
            self.assertEqual(config.base.hostname, host)
            self.assertEqual(config.model, model)
            self.assertEqual(config.voices, voices)
            self.assertEqual(config.timeout, 12.0)
            self.assertEqual(config.fallback, "kokoro")
        for setting, expected in (("0.1", 1.0), ("60", 30.0)):
            self.assertEqual(settings("http://127.0.0.1", VOICE_CLOUD_TTS_TIMEOUT_SECONDS=setting).timeout, expected)

    def test_key_file_precedence_and_voice_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud-key"
            path.write_text(API_KEY + "\n\n", encoding="utf-8")
            config = settings("http://127.0.0.1", VOICE_CLOUD_TTS_API_KEY_FILE=str(path),
                              VOICE_CLOUD_TTS_API_KEY="unused-test-key", VOICE_CLOUD_TTS_MODEL="override-tts",
                              VOICE_CLOUD_TTS_VOICE="OverrideVoice", VOICE_CLOUD_TTS_VOICES='{"my alias":"Mapped"}')
        self.assertTrue(hmac.compare_digest(config.key, API_KEY))
        self.assertEqual(config.voices, {"default": "OverrideVoice", "my alias": "Mapped"})
        self.assertEqual(config.model, "override-tts")

    def test_invalid_base_urls_and_missing_key(self):
        for base in ("http://localhost", "http://127.0.0.2", "http://127.0.0.1.example.com", "ftp://127.0.0.1",
                     "https://user:pass@example.com", "https://example.com?", "https://example.com#",
                     "https://example.com?key=hidden", "https://example.com#junk", "https://", "https://example.com:0",
                     "https://example.com:90000", "https://exa\nmple.com"):
            with self.assertRaisesRegex(ValueError, "Invalid VOICE_CLOUD_TTS_BASE_URL"):
                settings(base)
        with self.assertRaisesRegex(ValueError, "Configure a valid cloud TTS API key"):
            CloudTTS.from_environment({"VOICE_TTS_PROVIDER": "gemini"})

    def test_cloud_stt_configuration_and_shared_key_fallback(self):
        self.assertIsNone(CloudSTT.from_environment({}))
        self.assertIsNone(CloudSTT.from_environment({"VOICE_STT_PROVIDER": "sensevoice"}))
        cfg = CloudSTT.from_environment({
            "VOICE_STT_PROVIDER": "openrouter",
            "VOICE_CLOUD_TTS_API_KEY": API_KEY,
        })
        self.assertEqual(cfg.base.hostname, "openrouter.ai")
        self.assertEqual(cfg.model, "qwen/qwen3.8-omni-flash")
        self.assertEqual(cfg.fallback, "sensevoice")
        self.assertTrue(hmac.compare_digest(cfg.key, API_KEY))
        with self.assertRaisesRegex(ValueError, "Configure a valid cloud STT API key"):
            CloudSTT.from_environment({"VOICE_STT_PROVIDER": "openrouter"})


if __name__ == "__main__":
    unittest.main()
