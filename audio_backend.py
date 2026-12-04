"""Native audio input and text output through OpenAI Chat Completions."""

import base64
import binascii
import json
import os
from pathlib import Path
import stat
import subprocess
import time


MODELS = ("gpt-audio-1.5", "gpt-audio")
KEY_FILE = Path.home() / "Library/Application Support/LocalLLM/openai-api-key"
ENDPOINT = "https://api.openai.com/v1/chat/completions"
TIMEOUT_SECONDS = 180
MAX_RESPONSE_BYTES = 1024 * 1024
SAFE_ERROR_CODES = {
    "invalid_api_key", "insufficient_quota", "credit_balance_exhausted", "rate_limit_exceeded",
    "model_not_found", "context_length_exceeded", "invalid_value",
    "unsupported_value", "unsupported_parameter", "invalid_request_error",
    "invalid_audio", "server_error", "billing_hard_limit_reached",
    "unsupported_country_region_territory",
}


class AudioError(Exception):
    def __init__(self, status, message, code=None, upstream_status=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.upstream_status = upstream_status


def _api_key():
    raw = os.environ.get("OPENAI_API_KEY")
    try:
        if raw:
            key = raw.encode("ascii")
        else:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(KEY_FILE, flags), "rb") as handle:
                info = os.fstat(handle.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600):
                    raise ValueError()
                key = handle.read(4097).removesuffix(b"\n").removesuffix(b"\r")
        if not 1 <= len(key) <= 2048 or any(c < 33 or c > 126 for c in key):
            raise ValueError()
        return key
    except (OSError, ValueError):
        raise AudioError(503, "Configure a valid OpenAI API key for native audio.",
                         "openai_api_key_unavailable") from None


def _validate_audio(audio):
    if not isinstance(audio, dict) or set(audio) != {"format", "data"}:
        raise ValueError("input_audio must contain format and data.")
    kind, data = audio["format"], audio["data"]
    if kind not in ("wav", "mp3") or not isinstance(data, str) or not data:
        raise ValueError("Use base64 data with input_audio format wav or mp3.")
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("The audio contains invalid base64.") from None
    if kind == "wav":
        valid = raw[:4] in (b"RIFF", b"RF64", b"RIFX", b"BW64") and raw[8:12] == b"WAVE"
    else:
        valid = raw.startswith(b"ID3") or (len(raw) >= 4 and raw[0] == 255 and raw[1] & 0xe0 == 0xe0)
    if not valid:
        raise ValueError("The audio header does not match the declared format.")


def _validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty array.")
    for message in messages:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError("Each audio model message must contain role and content.")
        role, content = message["role"], message["content"]
        if role not in ("system", "developer", "user", "assistant"):
            raise ValueError("Supported roles are system, developer, user and assistant.")
        if isinstance(content, str):
            continue
        if not isinstance(content, list) or not content:
            raise ValueError("Message content must be text or a nonempty array of parts.")
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("Each content part must be an object.")
            if part.get("type") == "text" and set(part) == {"type", "text"} and isinstance(part["text"], str):
                continue
            if role == "user" and part.get("type") == "input_audio" and set(part) == {"type", "input_audio"}:
                _validate_audio(part["input_audio"])
                continue
            raise ValueError("Use text parts or input_audio parts in user messages.")


def _post(body, key):
    # Send the key via an inherited pipe and JSON via stdin. Neither is a curl
    # argument, an environment variable of the child, or a temporary file.
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb") as header:
        with os.fdopen(writer, "wb") as out:
            out.write(b"Authorization: Bearer " + key + b"\n")
        command = [
            "/usr/bin/curl", "--disable", "--silent", "--proto", "=https",
            "--no-location", "--max-time", str(TIMEOUT_SECONDS),
            "--max-filesize", str(MAX_RESPONSE_BYTES), "--request", "POST",
            "--header", "Content-Type: application/json", "--header", f"@/dev/fd/{reader}",
            "--data-binary", "@-", "--write-out", "\\n%{http_code}", ENDPOINT,
        ]
        env = {name: value for name, value in os.environ.items() if name.lower() in (
            "https_proxy", "all_proxy", "no_proxy",
        )}
        deadline = time.monotonic() + TIMEOUT_SECONDS
        try:
            result = subprocess.run(
                command, input=body, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=env, pass_fds=(header.fileno(),), timeout=deadline - time.monotonic(),
            )
        except subprocess.TimeoutExpired:
            raise AudioError(504, "OpenAI audio completion timed out.", "upstream_timeout") from None
        except OSError:
            raise AudioError(502, "Could not connect to the OpenAI audio service.", "upstream_unavailable") from None
    raw, _, status = result.stdout.rpartition(b"\n")
    upstream_status = int(status) if len(status) == 3 and status.isdigit() and status != b"000" else None
    if result.returncode == 28 or time.monotonic() >= deadline:
        raise AudioError(504, "OpenAI audio completion timed out.", "upstream_timeout", upstream_status)
    if result.returncode or upstream_status is None or len(raw) > MAX_RESPONSE_BYTES:
        raise AudioError(502, "Could not read the OpenAI audio response.", "upstream_unavailable", upstream_status)
    return upstream_status, raw


def complete(messages, model):
    if model not in MODELS:
        raise ValueError("Unknown native audio model.")
    _validate_messages(messages)
    payload = {"model": model, "modalities": ["text"], "messages": messages}
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "backslashreplace")
    status, raw = _post(body, _api_key())
    try:
        response = json.loads(raw)
    except (ValueError, RecursionError):
        response = None
    if status != 200:
        error = response.get("error") if isinstance(response, dict) else None
        code = error.get("code") if isinstance(error, dict) else None
        safe_code = code if isinstance(code, str) and code in SAFE_ERROR_CODES else None
        local_status = {400: 400, 408: 504, 413: 413, 422: 422, 429: 429, 504: 504}.get(status, 502)
        raise AudioError(local_status, "The OpenAI audio service rejected the request.", safe_code, status)
    try:
        choice = response["choices"][0]
        message = choice["message"]
        text = message["content"]
        reason = choice["finish_reason"]
        if message["role"] != "assistant" or not isinstance(text, str) or message.get("refusal"):
            raise ValueError()
        if reason not in ("stop", "length", "content_filter") or (reason != "stop" and not text.strip()):
            raise ValueError()
        return text, reason
    except (KeyError, IndexError, TypeError, ValueError):
        raise AudioError(502, "OpenAI did not return a text completion.", "invalid_upstream_response", status) from None
