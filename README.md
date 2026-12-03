# hermes-whisper-transcribe

A Hermes Agent plugin that lets the agent **transcribe any audio or video file** with a local
[whisper.cpp](https://github.com/ggml-org/whisper.cpp) server — on the same machine or elsewhere on
your network.

Hermes' built-in speech-to-text is bound to the microphone: the desktop voice stream posts to
`/api/audio/transcribe`, which only accepts `audio/*` or `video/webm`, and no tool exposes
transcription of an arbitrary file. Ask the agent to transcribe a `.mp4` and it has nothing to call.
This plugin adds that missing tool.

```
you:  transcribe D:\recordings\standup.mp4
tool: {"saved_to": "D:\\recordings\\standup.txt", "words": 8123, "seconds": 41.2,
       "preview": "[00:00] Morning everyone..."}
```

## What it does

- `POST`s the file to an OpenAI-compatible `/v1/audio/transcriptions` endpoint.
- Writes the transcript next to the source as `<name>.txt` (configurable) and returns the path.
- Timestamps every line from the server's `verbose_json` segments: `[01:12] so the rollout slips…`.
- Accepts **any format ffmpeg can read** — mp4, mov, mkv, webm, avi, m4a, mp3, wav, flac, ogg,
  opus, wma — because the decoding happens on the server via ffmpeg.
- **Always saves the complete transcript first**, then returns only its path plus a short preview.
  Never inlines the text, and there is no switch to make it: a three-hour meeting is hundreds of
  thousands of characters, and a small local model handed that much in one tool result will
  summarise its own hallucination. The file is the evidence; the preview is a hint.

## Install

```bash
git clone https://github.com/olympus-sys-daemon/hermes-whisper-transcribe.git \
  ~/.hermes/plugins/whisper-transcribe
hermes plugins enable whisper-transcribe
hermes plugins config whisper-transcribe      # set the endpoint
```

Windows (PowerShell):

```powershell
git clone https://github.com/olympus-sys-daemon/hermes-whisper-transcribe.git `
  "$env:LOCALAPPDATA\hermes\plugins\whisper-transcribe"
hermes plugins enable whisper-transcribe
hermes plugins config whisper-transcribe
```

Then point `endpoint` at your whisper server, for example `http://127.0.0.1:8081/v1` or
`http://192.168.1.50:8081/v1`.

## Serving the other end

Any OpenAI-compatible whisper server works. `whisper.cpp`'s is the simplest:

```bash
./build/bin/whisper-server -m models/ggml-large-v3-turbo.bin \
  --host 0.0.0.0 --port 8081 --convert \
  --request-path /v1/audio/transcriptions --inference-path ""
```

`--convert` is what lets the server accept video containers and exotic audio: it shells out to
ffmpeg. Debian/Ubuntu splits ggml backends into separate packages — install
`libggml0-backend-vulkan` (or the `-cuda`/`-hip` equivalent) to get off the CPU.

## Language: the one trap worth knowing

`whisper-server` defaults to `-l en`. If the plugin sends no `language` field, the server force-decodes
everything as English — so Romanian audio comes back as English-sounding nonsense rather than a
Romanian transcript. Two ways out:

- Start the server with `-l auto` so unqualified requests auto-detect, or
- Set `language` in the plugin config (`ro`, `de`, `fr`, …) — the reliable choice for a monolingual
  recording, because auto-detection runs per 30-second window and can flap between languages on a long
  file.

Whisper also has a `translate` task that renders any language as English. If your output is *coherent*
English instead of scrambled English, check whether the `task` set on the server.

## Large files and proxies

The upload streams the file from disk in 1 MiB chunks instead of building the whole multipart body in
memory, so a 1 GB screen recording does not become two copies in RAM.

It also bypasses the system proxy (`ProxyHandler({})`). On a managed laptop, Python picks up the
Windows proxy settings, and a corporate security agent can accept the connection to a LAN address and
then stall on a large body — the server sees the request headers, receives zero bytes, and logs
nothing while the tool appears to hang. Sending straight to the LAN address avoids that entirely.

## Settings

| Key | Default | Meaning |
| --- | --- | --- |
| `endpoint` | `http://127.0.0.1:8081/v1` | Base URL of the whisper server |
| `timeout` | `7200` | Per-file timeout in seconds |
| `timestamps` | `true` | Write `[mm:ss]` lines from the server's segments |
| `language` | `""` | Force a language code; blank lets Whisper detect it |
| `out_dir` | `""` | Write `.txt` here instead of beside the source (read-only folders, network shares) |

Every call writes `<stem>.txt` before returning. If that write fails the tool returns an error
naming the path and pointing at `out_dir` — it will not fall back to dumping the text into the
conversation.

## Tool

`transcribe_media` (toolset `whisper`)

| Argument | Type | Meaning |
| --- | --- | --- |
| `path` | string | Absolute path to the audio or video file |
| `language` | string | Optional language code |
| `language` | string | Optional language code such as `ro` |

Returns JSON: `source`, `saved_to`, `words`, `chars`, `seconds`, and a `preview` (320 characters).
The word `transcript` never appears in a successful result — that is the point. Errors come back as `{"error": "..."}` with the reason — an unreachable server, an
empty file, or undecodable input all say so plainly.

## Notes

- Nothing leaves your network: the file goes to the whisper server you configured.
- The transcript is produced by Whisper, not by the language model. The model only ever *reads* it,
  so the `.txt` on disk is the verbatim record and any summary is model output.
- No dependency beyond the Python standard library.

## License

MIT
