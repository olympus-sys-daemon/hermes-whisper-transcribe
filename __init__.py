"""whisper-transcribe — let the agent transcribe audio/video files on a local whisper.cpp server.

Hermes' own speech-to-text is bound to the microphone stream: ``/api/audio/transcribe`` accepts the
desktop voice blob (``audio/*`` or ``video/webm``) and nothing else, and no tool exposes transcription
of an arbitrary file. Handing the agent an ``.mp4`` therefore had nowhere to go. This plugin adds one
tool, ``transcribe_media``, that POSTs a file to any OpenAI-compatible whisper server — a whisper.cpp
``whisper-server`` on the LAN or on localhost — and returns the text.

Settings (Settings → Plugins → whisper-transcribe, or ``hermes plugins config whisper-transcribe``):
``endpoint`` (base URL ending in ``/v1``), ``timeout``, ``language``, ``timestamps`` and ``out_dir``.

The contract is deliberately one-way: every call writes the **complete** transcript to a ``.txt`` on
disk before returning, and the tool result carries only a path plus a short preview. A three-hour
meeting is hundreds of thousands of characters; inlining that would blow the context window and a
small model would summarise its own hallucination. Saving is not optional and there is no switch to
turn it off.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TOOLSET = "whisper"
TOOL_NAME = "transcribe_media"
DEFAULT_ENDPOINT = "http://127.0.0.1:8081/v1"

SCHEMA = {
    "name": TOOL_NAME,
    "description": (
        "Transcribe an audio or video file to text with the local Whisper server. Any format ffmpeg "
        "can read works: mp4, mov, mkv, webm, avi, m4a, mp3, wav, flac, ogg, opus, wma. Long "
        "transcripts are saved next to the source as "
        "ALWAYS saves the complete transcript to <name>.txt and returns only its path plus a short "
        "preview; it never returns the transcript itself. Read that file with read_file to answer. "
        "whole thing. Use this instead of guessing at audio content."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute path to the audio or video file (Windows paths are fine).",
            },
            "language": {
                "type": "string",
                "description": "Optional language code such as en or ro. Omit to use the server default.",
            },
        },
        "required": ["path"],
    },
}


def _error(message: str) -> str:
    return json.dumps({"error": str(message)}, ensure_ascii=False)


def _setting(ctx, key: str, default: Any, cast=None) -> Any:
    try:
        value = ctx.get_config(key, default)
    except Exception:  # an old manifest or a locked config must not break the tool
        return default
    if value is None or value == "":
        return default
    if cast is not None:
        try:
            return cast(value)
        except (TypeError, ValueError):
            return default
    return value


def _endpoint(ctx) -> str:
    base = str(_setting(ctx, "endpoint", DEFAULT_ENDPOINT)).strip().rstrip("/")
    if not base:
        base = DEFAULT_ENDPOINT.rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = "http://" + base
    return base + "/audio/transcriptions"


def _stamp(seconds: float) -> str:
    total = int(seconds)
    return f"[{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}]" if total >= 3600 \
        else f"[{total // 60:02d}:{total % 60:02d}]"


def _post(url: str, path: Path, language: str | None, timeout: float,
          timestamps: bool = True) -> str:
    boundary = "----hermes" + uuid.uuid4().hex
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    chunks: list[bytes] = []

    def field(name: str, value: str) -> None:
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )

    field("model", "whisper-1")
    field("response_format", "verbose_json" if timestamps else "json")
    if language:
        field("language", language)
    chunks.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n".encode()
    )
    tail = f"\r\n--{boundary}--\r\n".encode()
    head = b"".join(chunks)
    size = path.stat().st_size

    class _Body:
        """Streams head, then the file, then the closing boundary — no second full copy in RAM."""

        def __init__(self) -> None:
            self._length = len(head) + size + len(tail)
            self._sent = False

        def __len__(self) -> int:
            return self._length

        def __iter__(self):
            if self._sent:
                return iter(())
            self._sent = True
            return self._gen()

        def _gen(self):
            yield head
            with open(path, "rb") as fh:
                while chunk := fh.read(1 << 20):
                    yield chunk
            yield tail

    body = _Body()
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                 "Content-Length": str(len(body))},
    )
    # A LAN endpoint must not go through a system/corporate proxy: those often accept the
    # connection and then stall on a large body, which looks exactly like a hung server.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8", "replace"))
    text = payload.get("text")
    if not isinstance(text, str):
        raise RuntimeError(str(payload.get("error") or f"server returned no text: {str(payload)[:200]}"))
    segments = payload.get("segments") if timestamps else None
    if isinstance(segments, list) and segments:
        lines = []
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            body = str(seg.get("text") or "").strip()
            if body:
                lines.append(f"{_stamp(float(seg.get('start') or 0))} {body}")
        if lines:
            return "\n".join(lines)
    return text.strip()


def _run(ctx, args: dict) -> str:
    raw = (args or {}).get("path") or ""
    if not isinstance(raw, str) or not raw.strip():
        return _error("path is required")
    path = Path(os.path.expandvars(os.path.expanduser(raw.strip().strip('"'))))
    if not path.exists():
        return _error(f"no such file: {path}")
    if not path.is_file():
        return _error(f"not a file: {path}")
    if path.stat().st_size == 0:
        return _error(f"file is empty: {path}")

    language = (args.get("language") or _setting(ctx, "language", "") or "").strip() or None
    timeout = float(_setting(ctx, "timeout", 7200, int))
    timestamps = bool(_setting(ctx, "timestamps", True, bool))
    out_dir = str(_setting(ctx, "out_dir", "") or "").strip()
    url = _endpoint(ctx)

    started = time.time()
    try:
        text = _post(url, path, language, timeout, timestamps)
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        if "Failed to load" in body:
            return _error(
                f"the server could not decode {path.name} as audio or video "
                f"(it uses ffmpeg; unsupported or corrupt input). Raw reply: {body[:200]}")
        return _error(f"whisper server returned HTTP {exc.code} from {url}: {body or exc.reason}")
    except urllib.error.URLError as exc:
        return _error(
            f"cannot reach the whisper server at {url} ({exc.reason}). "
            "Check the plugin's endpoint setting and that the server is running."
        )
    except Exception as exc:  # noqa: BLE001 - surface anything as a tool error, never crash the loop
        return _error(f"transcription failed: {type(exc).__name__}: {exc}")

    elapsed = time.time() - started
    words = len(text.split())
    target = (Path(out_dir).expanduser() / f"{path.stem}.txt") if out_dir else path.with_suffix(".txt")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
    except OSError as exc:
        return _error(
            f"transcribed {words} words but could not write {target}: {exc}. "
            "Set the plugin's out_dir to a writable directory and retry.")

    return json.dumps({
        "source": str(path),
        "saved_to": str(target),
        "words": words,
        "chars": len(text),
        "seconds": round(elapsed, 1),
        "preview": text[:320] + ("…" if len(text) > 320 else ""),
        "note": (
            "The complete transcript is saved at saved_to. Answer the user's question by reading "
            "that file with read_file; quote at most two short lines with timestamps. Never paste "
            "the whole transcript into the reply."
        ),
    }, ensure_ascii=False)


def register(ctx) -> None:
    def handler(args: dict, **kwargs) -> str:
        return _run(ctx, args)

    ctx.register_tool(
        name=TOOL_NAME, toolset=TOOLSET, schema=SCHEMA, handler=handler,
        description="Transcribe audio/video with the local Whisper server", emoji="🎙️",
    )
    logger.info("whisper-transcribe registered %s (endpoint=%s)", TOOL_NAME, _endpoint(ctx))
