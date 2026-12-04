# Debian Voice Gateway deployment

The public repository's Compose file is a baseline for the release documented
here. The [homelab deployment Compose](https://github.com/wbw1537/My_Server/blob/main/services/homeview-voice-gateway/compose.yml)
adds cloud STT configuration for the matching deployed Gateway revision. Use
[homelab operations](https://github.com/wbw1537/My_Server/blob/main/OPERATIONS.md#debian-voice-gateway) for the current provider
configuration and rollback evidence.

Build an immutable Linux amd64 image on the development host. Use the
offline runtime and the two model directories from the SHA-256-verified
CR-20261122-007 package documented in [DEBIAN_BENCHMARK.md](DEBIAN_BENCHMARK.md).
The package was tested on Debian without AVX. The runtime image adds no
dependency or model downloads at startup.

Extract only `runtime` and `models` to an empty build context and copy the
versioned `gateway.py` there. Exclude `__pycache__` folders, benchmark tools,
and model `test_wavs` and `test_wav` folders. The pinned Dockerfile expects that
directory layout. Build with a source-revision label and use a verified image
archive to install on Debian.

The [Compose configuration](deploy/compose.yml) runs as UID/GID 10002 on the
internal `backend` network and the Compose default network, with zero
published host ports. The Personal Agent uses the shared backend network.
The default network provides outbound access to the configured cloud speech
provider. The gateway stores no audio, transcripts or model conversation context.

Compose mounts `${HOMEVIEW_VOICE_SECRETS_PATH:-/etc/voice-gateway}`
read-only at `/run/voice-secrets`. Place the dedicated bearer in `gateway-token`
and make the directory and credential file accessible to UID/GID 10002. The
Personal Agent reads the same value from its own protected credential file.
To enable cloud speech, place the separate upstream key in the mounted directory,
set `VOICE_CLOUD_TTS_API_KEY_FILE` to its container path, and set
`VOICE_TTS_PROVIDER` to `gemini` or `openrouter`. See the provider settings in
[README.md](README.md#speech-providers-and-request-limits).

Compose defaults to SenseVoice Mandarin transcription and Kokoro speech with
`default`, `female` and `male` voice aliases. Kokoro's measured latency makes
short replies the intended use. Long requests may exceed the Personal Agent's
edge deadline.

## Local release validation

Gateway image source is `cf91d912f68724487e0aa15f8a4e736e429d025b` and
Agent image source is `c00faa83c207aeff35f216e2794a5599f9b8ee02`. Both
Linux amd64 archives were built and imported on Fedora. Compose started
the Voice Gateway with no published ports, a read-only root filesystem,
UID/GID 10002, 1536 MiB of memory and zero swap allowance.

Via the Agent in the isolated Compose test, the public Mandarin WAV
preserved all three expected phrases in 540 ms. Short synthesis returned
9,069 bytes of MP3 in 4,222 ms. While synthesis was running, a parallel
STT request returned HTTP 429. With the Gateway stopped, its audio proxy
returned HTTP 502 and the Agent's fixture text runner returned HTTP 200.
The temporary containers, networks and synthetic credentials were removed.
Production audio ingress and physical-device acceptance remain pending.

## Debian rollout

CR-20261122-010 installed the pinned Gateway image on voice-host,
on the internal `homeview-voice-backend` network. Its two clients in the
network membership are the Gateway and the Personal Agent. The Gateway
publishes no host port. Use the Agent's existing loopback port 4180 and
the Agent bearer when calling the two audio routes.

The deployed service matched all three public WAV reference phrases in
987 ms and generated a 2.138-second, 24 kHz WAV for a short synthetic
sentence in 5,962 ms. Unauthenticated audio got HTTP 401, and a parallel
request during synthesis got 429. Stopping the Gateway yielded HTTP 502
for audio while the real text request succeeded in 799 ms. The Gateway
was restored and passed its health check. NodeDeck audio ingress,
acoustic playback, and longer-utterance quality remain separate stages.
