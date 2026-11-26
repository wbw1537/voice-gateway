"""Run the prototype on loopback with real models and a public test recording."""
import argparse
import io
import json
import os
import re
import select
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import av

from gateway import decode_audio

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def opus_webm(data):
    audio = decode_audio(data)
    output = io.BytesIO()
    with av.open(output, mode="w", format="webm") as container:
        stream = container.add_stream("libopus", rate=16_000)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(audio.reshape(1, -1), format="fltp", layout="mono")
        frame.sample_rate = 16_000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return output.getvalue()


def multipart(audio):
    boundary = "homeview-" + uuid.uuid4().hex
    start = [f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n"
             for key, value in (("model", "whisper-1"), ("language", "zh"))]
    start.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"input.webm\"\r\n"
                 "Content-Type: audio/webm\r\n\r\n")
    return "".join(start).encode() + audio + f"\r\n--{boundary}--\r\n".encode(), boundary


def test(url, token, sample):
    def request(path, data=None, kind=None, authenticated=True):
        headers = {}
        if authenticated:
            headers["Authorization"] = "Bearer " + token
        if kind:
            headers["Content-Type"] = kind
        req = urllib.request.Request(url + path, data=data, headers=headers)
        try:
            with OPENER.open(req, timeout=35) as response:
                return response.status, response.headers.get_content_type(), response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get_content_type(), error.read()

    assert request("/v1/models")[0] == 404
    assert request("/docs")[0] == 404
    assert request("/v1/audio/speech", b"{}", "application/json", authenticated=False)[0] == 401
    assert request("/v1/audio/speech", b" " * 17_000, "application/json")[0] == 413
    assert request("/v1/audio/speech", b"", "application/json")[0] == 400

    audio, boundary = multipart(opus_webm(sample))
    start = time.monotonic()
    status, _, result = request("/v1/audio/transcriptions", audio, "multipart/form-data; boundary=" + boundary)
    transcript = json.loads(result)["text"]
    assert status == 200 and "开放时间" in transcript and "9点" in transcript and "5点" in transcript, transcript
    stt_s = time.monotonic() - start
    audio, boundary = multipart(b"not audio")
    assert request("/v1/audio/transcriptions", audio, "multipart/form-data; boundary=" + boundary)[0] == 422

    outputs = []
    for voice, kind in (("female", "wav"), ("male", "mp3")):
        payload = json.dumps({
            "model": "tts-1", "voice": voice, "input": "客厅温度是二十三度。", "response_format": kind,
        }).encode()
        start = time.monotonic()
        status, received, audio = request("/v1/audio/speech", payload, "application/json")
        speech_s = time.monotonic() - start
        assert status == 200 and received == {"mp3": "audio/mpeg", "wav": "audio/wav"}[kind]
        with av.open(io.BytesIO(audio)) as output:
            stream = output.streams.audio[0]
            seconds = sum(frame.samples for frame in output.decode(audio=0)) / stream.rate
        assert stream.rate == 24_000 and 0.5 <= seconds <= 10
        outputs.append({"voice": voice, "format": kind, "seconds_audio": round(seconds, 3),
                        "seconds_http": round(speech_s, 3)})
    print(json.dumps({"webm_transcript": transcript, "stt_http_s": round(stt_s, 3), "speech": outputs},
                     ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sensevoice", type=Path)
    parser.add_argument("kokoro", type=Path)
    args = parser.parse_args()
    token = "smoke-test-" + uuid.uuid4().hex
    environment = {**os.environ, "VOICE_GATEWAY_TOKEN": token, "VOICE_GATEWAY_TOKEN_FILE": "",
                   "VOICE_SENSEVOICE_PATH": str(args.sensevoice), "VOICE_KOKORO_PATH": str(args.kokoro),
                   "VOICE_GATEWAY_LANGUAGE": "zh", "VOICE_GATEWAY_VOICES": '{"female":3,"male":58}'}
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "gateway:environment_app", "--factory",
         "--host", "127.0.0.1", "--port", "0", "--no-access-log"],
        stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, env=environment,
    )
    try:
        deadline = time.monotonic() + 25
        ready = b""
        while time.monotonic() < deadline and process.poll() is None:
            if select.select([process.stderr], [], [], 0.2)[0]:
                ready += os.read(process.stderr.fileno(), 8192)
                endpoint = re.search(rb"Uvicorn running on (http://127\.0\.0\.1:\d+)", ready)
                if endpoint:
                    test(endpoint.group(1).decode(), token, (args.sensevoice / "test_wavs/zh.wav").read_bytes())
                    return
        raise RuntimeError("Gateway did not start within the deadline")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stderr.close()


if __name__ == "__main__":
    main()
