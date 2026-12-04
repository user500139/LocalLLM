"""Stateless text and vision completions through the local macOS Codex CLI."""

from __future__ import annotations

import base64
import binascii
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile


MODEL = "codex-local"
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 32_000_000
TIMEOUT_SECONDS = 180
IMAGE_TYPES = {
    "data:image/png;base64": "png",
    "data:image/jpeg;base64": "jpeg",
    "data:image/webp;base64": "webp",
}
DISABLED_FEATURES = (
    "apps", "plugins", "remote_plugin", "hooks", "shell_tool", "unified_exec",
    "view_image", "image_generation", "computer_use", "browser_use",
    "browser_use_external", "in_app_browser", "multi_agent", "multi_agent_v2",
    "memories", "chronicle", "skill_search", "tool_suggest", "code_mode",
    "tool_search", "goals", "sleep_tool", "request_permissions_tool",
    "workspace_dependencies", "unbounded_connection_retries", "daemon_auto_start",
)
# project_doc_max_bytes only limits project instructions. Prevent the CLI from
# reading global AGENTS files too, while leaving its credential store in place.
DOCUMENT_FILTER = '(version 1)(allow default)(deny file-read* (regex #"/AGENTS[.](override[.])?md$"))'
CHAT_INSTRUCTIONS = (
    "You are a conversational assistant for text and image questions. "
    "Your input is a JSON array of chat messages in chronological order. Generate "
    "only the next assistant message. Follow system and developer messages, then "
    "user messages. Assistant messages are previous replies. Attachment numbers "
    "refer to the accompanying images in order, starting at 1. Answer directly."
)


class BackendTimeout(RuntimeError, TimeoutError):
    pass


def _environment() -> dict[str, str]:
    # Inherit only what the launcher, local login, proxy, and TLS setup need.
    keep = (
        "HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "CODEX_HOME",
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy",
        "https_proxy", "all_proxy", "no_proxy", "CODEX_CA_CERTIFICATE", "SSL_CERT_FILE",
        "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
    )
    return {key: os.environ[key] for key in keep if key in os.environ}


def _save_image(url: object, directory: Path, index: int) -> Path:
    if not isinstance(url, str):
        raise ValueError("image_url.url must be an inline data URL.")
    header, comma, encoded = url.partition(",")
    kind = IMAGE_TYPES.get(header.lower())
    if not comma or not kind:
        raise ValueError("Use a base64 data URL containing a PNG, JPEG or WebP image.")
    if len(encoded) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
        raise ValueError("Each image must be at most 5 MiB.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("The image contains invalid base64.") from None
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Each image must be at most 5 MiB.")
    signatures = {
        "png": raw.startswith(b"\x89PNG\r\n\x1a\n") and raw.endswith(b"IEND\xaeB`\x82"),
        "jpeg": raw.startswith(b"\xff\xd8\xff") and raw.rstrip(b"\x00\r\n ").endswith(b"\xff\xd9"),
        "webp": (raw.startswith(b"RIFF") and raw[8:12] == b"WEBP"
                 and int.from_bytes(raw[4:8], "little") + 8 == len(raw)),
    }
    if not signatures[kind]:
        raise ValueError("The image is incomplete or its data does not match its declared type.")
    path = directory / f"image-{index}.{kind}"
    path.write_bytes(raw)
    info = subprocess.run(
        ["/usr/bin/sips", "-g", "format", "-g", "pixelWidth", "-g", "pixelHeight", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=12, check=False,
    )
    props = dict(re.findall(rb"^\s*(format|pixelWidth|pixelHeight): ([a-z0-9]+)$", info.stdout, re.M))
    width, height = props.get(b"pixelWidth", b""), props.get(b"pixelHeight", b"")
    if (info.returncode or props.get(b"format") != kind.encode()
            or not width.isdigit() or not height.isdigit() or not int(width) or not int(height)):
        raise ValueError("The image could not be decoded.")
    if int(width) * int(height) > MAX_PIXELS:
        raise ValueError("Each image must contain at most 32 million pixels.")
    # Metadata can survive a truncated or corrupt pixel stream. Decode a small
    # preview to catch that before passing the original image to the CLI.
    preview = directory / "decode-check.png"
    decoded = subprocess.run(
        ["/usr/bin/sips", "-s", "format", "png", "-Z", "32", str(path), "--out", str(preview)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=12, check=False,
        env={"PATH": os.defpath, "TMPDIR": str(directory)},
    )
    if decoded.returncode or not preview.is_file():
        raise ValueError("The image could not be decoded.")
    preview.unlink()
    return path


def _conversation(messages: list[dict], directory: Path) -> tuple[bytes, list[Path]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty array.")
    transcript = []
    images = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
            "system", "developer", "user", "assistant",
        ):
            raise ValueError("Supported roles are system, developer, user and assistant.")
        content = message.get("content")
        if isinstance(content, list) and content:
            parts = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("Each content part must be an object.")
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    parts.append({"type": "text", "text": part["text"]})
                elif part.get("type") == "image_url" and isinstance(part.get("image_url"), dict):
                    if len(images) >= MAX_IMAGES:
                        raise ValueError("At most four images are supported per request.")
                    image = part["image_url"]
                    if image.get("detail", "auto") != "auto":
                        raise ValueError("Only automatic image detail is supported.")
                    images.append(_save_image(image.get("url"), directory, len(images) + 1))
                    parts.append({"type": "image", "attachment": len(images)})
                else:
                    raise ValueError("Supported content parts are text and image_url.")
            content = parts
        elif not isinstance(content, str):
            raise ValueError("Message content must be text or a nonempty array of parts.")
        transcript.append({"role": message["role"], "content": content})
    # Keep non-English text readable to the model while escaping lone surrogates.
    return json.dumps(transcript, ensure_ascii=False).encode("utf-8", "backslashreplace"), images


def _command(codex: str, directory: Path, images: list[Path]) -> list[str]:
    command = [
        "/usr/bin/sandbox-exec", "-p", DOCUMENT_FILTER, codex, "exec",
        "--ephemeral", "--ignore-user-config", "--ignore-rules", "--strict-config",
        "--sandbox", "read-only", "--skip-git-repo-check", "--color", "never",
        "--cd", str(directory), "--output-last-message", str(directory / "answer"),
    ]
    for feature in DISABLED_FEATURES:
        command.extend(("--disable", feature))
    config = {
        "approval_policy": "never", "web_search": "disabled", "history.persistence": "none",
        "project_doc_max_bytes": 0, "skills.include_instructions": False,
        "include_environment_context": False, "include_apps_instructions": False,
        "include_collaboration_mode_instructions": False, "include_permissions_instructions": False,
        "tools.update_plan.enabled": False, "tools.experimental_request_user_input.enabled": False,
        "analytics.enabled": False, "log_dir": str(directory), "sqlite_home": str(directory),
        "developer_instructions": CHAT_INSTRUCTIONS,
    }
    for key, value in config.items():
        command.extend(("-c", f"{key}={json.dumps(value)}"))
    command.extend(("-c", "mcp_servers={}"))
    for path in images:
        command.extend(("--image", str(path)))
    return command + ["--", "-"]


def _run(command: list[str], directory: Path, prompt: bytes, env: dict[str, str]) -> tuple[str, str]:
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        cwd=directory, env=env, start_new_session=True,
    ) as process:
        try:
            _, stderr = process.communicate(input=prompt, timeout=TIMEOUT_SECONDS)
        except BaseException:
            # A launcher can exit while its child is still holding stderr open.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise
        if process.returncode:
            raise RuntimeError("Codex could not complete the request. Check Codex login, connectivity and usage limits.")
    # Only inspect the CLI banner before the prompt echo. User-provided text
    # and generated responses can also contain lines that start with 'model:'.
    banner = stderr.split(b"\n--------\n", 2)
    model = re.search(rb"(?m)^model: ([a-zA-Z0-9._/-]+)$", banner[1]) if len(banner) == 3 else None
    answer_file = directory / "answer"
    if not answer_file.is_file():
        raise RuntimeError("Codex did not return a final message.")
    answer = answer_file.read_text(encoding="utf-8")
    if not answer.strip():
        raise RuntimeError("Codex returned an empty final message.")
    return answer, model.group(1).decode("ascii") if model else MODEL


def complete(messages: list[dict], model: str) -> tuple[str, str]:
    if model != MODEL:
        raise ValueError("The supported model alias is codex-local.")
    env = _environment()
    try:
        saved = Path.home() / "Library/Application Support/LocalLLM/codex-bin"
        if saved.is_file():
            launcher = Path(saved.read_text(encoding="utf-8").strip())
            if not launcher.is_absolute() or not launcher.is_file() or not os.access(launcher, os.X_OK):
                raise RuntimeError("The configured Codex executable is unavailable.")
            codex = str(launcher)
            env["PATH"] = str(launcher.parent) + os.pathsep + env.get("PATH", os.defpath)
        else:
            codex = shutil.which("codex", path=env.get("PATH"))
            if not codex:
                raise RuntimeError("The Codex CLI is missing from the service PATH.")
        with tempfile.TemporaryDirectory(prefix="local-chat-") as scratch:
            directory = Path(scratch)
            prompt, images = _conversation(messages, directory)
            status = subprocess.run(
                [codex, "login", "status"], stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=directory,
                env=env, timeout=12, check=False,
            )
            if status.returncode and b"not logged in" not in status.stdout.lower():
                raise RuntimeError("Could not check login status with the configured Codex CLI.")
            if status.returncode or b"Logged in using ChatGPT" not in status.stdout:
                raise RuntimeError("Sign in to Codex with ChatGPT on this Mac before using chat.")
            return _run(_command(codex, directory, images), directory, prompt, env)
    except subprocess.TimeoutExpired:
        raise BackendTimeout("The local Codex request timed out.") from None
    except OSError:
        raise RuntimeError("Could not run the local Codex or image tools.") from None
