"""Loopback HTTP adapter for the local Codex backend. Run with python3 server.py."""

import argparse
import fcntl
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import stat
import sys
from threading import BoundedSemaphore
import time
import uuid

import audio_backend
from backend import complete


HOST = "127.0.0.1"
DEFAULT_PORT = 18765
DEFAULT_TOKEN = Path.home() / "Library/Application Support/LocalLLM/api-token"
MODEL = "codex-local"
MAX_BODY = 32 * 1024 * 1024


def load_token(path):
    """Serialize concurrent starts and keep the token readable only by its owner."""
    path = path.expanduser()
    folder = path.parent
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder == DEFAULT_TOKEN.parent:
        info = folder.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise ValueError("The LocalLLM token directory must be owned by the current user.")
        folder.chmod(0o700)
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "r+b") as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise ValueError("The token file must be a regular file owned by the current user.")
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        raw = handle.read(4097)
        if not raw:
            raw = secrets.token_urlsafe(32).encode("ascii")
            handle.write(raw + b"\n")
            handle.flush()
            os.fsync(fd)
        token = raw.rstrip(b"\r\n")
        if not token or len(raw) > 4096 or any(c < 33 or c > 126 for c in token):
            raise ValueError("The token file must contain a single ASCII bearer token.")
        return token


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port, token):
        self.token = token
        self.created = int(time.time())
        self.connections = BoundedSemaphore(12)
        self.completions = BoundedSemaphore(2)
        super().__init__((HOST, port), Handler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(15)
        return connection, address

    def process_request(self, request, address):
        if not self.connections.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.connections.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.connections.release()


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalLLM"

    def log_message(self, format, *args):
        # URLs, headers, and model input can contain private data.
        pass

    def reply(self, status, data, headers=()):
        body = json.dumps(data, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except OSError:
            pass
        self.close_connection = True

    def error(self, status, message, kind="invalid_request_error", headers=()):
        self.reply(status, {"error": {"message": message, "type": kind}}, headers)

    def send_error(self, code, message=None, explain=None):
        # The standard implementation echoes unsupported request lines.
        self.error(code, self.responses.get(code, ("HTTP request failed",))[0])

    def allow_request(self, public=False):
        port = self.server.server_port
        hosts = self.headers.get_all("Host", [])
        allowed = {f"{HOST}:{port}", f"localhost:{port}"}
        if port == 80:
            allowed.update((HOST, "localhost"))
        if len(hosts) != 1 or hosts[0].lower() not in allowed or "Origin" in self.headers:
            self.error(403, "Use a local client and a loopback Host header.", "permission_error")
            return False
        if not public:
            auth = self.headers.get_all("Authorization", [])
            scheme, _, token = auth[0].partition(" ") if len(auth) == 1 else ("", "", "")
            if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode("latin-1"), self.server.token):
                self.error(401, "A valid local API token is required.", "authentication_error",
                           [("WWW-Authenticate", 'Bearer realm="LocalLLM"')])
                return False
        return True

    def do_GET(self):
        path = self.path.partition("?")[0]
        if not self.allow_request(public=path == "/health"):
            return
        if path == "/health":
            self.reply(200, {"status": "ok"})
        elif path == "/v1/models":
            models = [
                {"id": name, "object": "model", "created": self.server.created,
                 "owned_by": "local" if name == MODEL else "openai"}
                for name in (MODEL, *audio_backend.MODELS)
            ]
            self.reply(200, {"object": "list", "data": models})
        else:
            self.error(404, "Unknown endpoint.")

    def read_payload(self):
        if "Transfer-Encoding" in self.headers:
            self.error(400, "Send a JSON body with Content-Length.")
            return None
        if self.headers.get_content_type() != "application/json":
            self.error(415, "Content-Type must be application/json.")
            return None
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            self.error(411, "A single Content-Length is required.")
            return None
        size_text = lengths[0].lstrip("0") or "0"
        if len(size_text) > len(str(MAX_BODY)) or int(size_text) > MAX_BODY:
            self.error(413, "Request body exceeds 32 MiB.")
            return None
        size = int(size_text)
        try:
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError()
            payload = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError):
            self.error(400, "Request body must be a complete UTF-8 JSON object.")
            return None
        except OSError:
            self.error(408, "Timed out reading the request body.")
            return None
        if not isinstance(payload, dict):
            self.error(400, "Request body must be a JSON object.")
            return None
        return payload

    def do_POST(self):
        if not self.allow_request():
            return
        if self.path.partition("?")[0] != "/v1/chat/completions":
            self.error(404, "Unknown endpoint.")
            return
        if not self.server.completions.acquire(blocking=False):
            self.error(429, "Both local completion slots are busy.", "rate_limit_error", [("Retry-After", "1")])
            return
        try:
            self.chat()
        finally:
            self.server.completions.release()

    def chat(self):
        payload = self.read_payload()
        if payload is None:
            return
        if payload.get("stream", False) is not False:
            self.error(400, "Only non-streaming completions are supported. Set stream to false.")
            return
        n = payload.get("n", 1)
        if type(n) is not int or n != 1:
            self.error(400, "Only a single completion is supported. Set n to 1.")
            return
        model = payload.get("model", MODEL)
        native = model in audio_backend.MODELS
        fields = {"model", "messages", "stream", "n"}
        if native:
            fields.add("modalities")
            if payload.get("modalities", ["text"]) != ["text"]:
                self.error(400, 'Native audio models support only modalities ["text"].')
                return
        elif model != MODEL:
            self.error(400, "Unknown model. See /v1/models for available models.")
            return
        if payload.keys() - fields:
            self.error(400, "Supported fields for this model are " + ", ".join(sorted(fields)) + ".")
            return
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            self.error(400, "messages must be a nonempty array.")
            return
        try:
            if native:
                text, finish_reason = audio_backend.complete(messages, model)
            else:
                text, model = complete(messages, MODEL)
                finish_reason = "stop"
        except audio_backend.AudioError as exc:
            error = {"type": "upstream_error", "message": str(exc)}
            if exc.code:
                error["code"] = exc.code
            if exc.upstream_status is not None:
                error["upstream_status"] = exc.upstream_status
            self.reply(exc.status, {"error": error})
            return
        except ValueError as exc:
            self.error(400, str(exc))
            return
        except TimeoutError:
            self.error(504, "The local completion timed out.", "upstream_error")
            return
        except RuntimeError as exc:
            self.error(502, str(exc), "upstream_error")
            return
        except Exception:
            self.error(500, "Local completion failed.", "server_error")
            return
        self.reply(200, {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"loopback port (default {DEFAULT_PORT})")
    parser.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN, help="local bearer-token file")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        with LocalServer(args.port, load_token(args.token_file)) as server:
            print(f"LocalLLM listening on http://{HOST}:{args.port}/v1", flush=True)
            server.serve_forever()
    except (OSError, ValueError) as exc:
        sys.exit(f"LocalLLM startup failed: {exc}")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
