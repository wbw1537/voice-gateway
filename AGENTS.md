# Voice Gateway development

Use the [system architecture](https://github.com/wbw1537/personal-agent/blob/codex/homeview-agent/ARCHITECTURE.md) to locate the Personal Agent
audio proxy and its clients. Keep the [audio contract](README.md) aligned with
`gateway.py` and run `python -m unittest -v test_gateway` for provider or
request changes. Use the Agent audio proxy fixtures to check client-facing
changes. See [deployment](DEPLOYMENT.md) for template and homelab ownership.
