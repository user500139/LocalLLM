"""Contract tests using synthetic audio, local HTTP listeners and fake keys."""

import base64
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
import wave

import audio_backend
import server


def audio_messages():
    wav = io.BytesIO()
    with wave.open(wav, "wb") as clip:
        clip.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        clip.writeframes(b"\0\0" * 160)
    return [
        {"role": "system", "content": "Answer concisely."},
        {"role": "user", "content": "Listen."},
        {"role": "assistant", "content": "Ready."},
        {"role": "user", "content": [
            {"type": "text", "text": "What do you hear?"},
            {"type": "input_audio", "input_audio": {"format": "wav", "data": base64.b64encode(wav.getvalue()).decode()}},
        ]},
    ]


class AudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.local = server.LocalServer(0, b"test-local-token")
        cls.thread = Thread(target=cls.local.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.local.shutdown()
        cls.thread.join()
        cls.local.server_close()

    def request(self, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.local.server_port, timeout=5)
        headers = {"Authorization": "Bearer test-local-token", "Content-Type": "application/json"}
        try:
            if payload is None:
                conn.request("GET", "/v1/models", headers=headers)
            else:
                conn.request("POST", "/v1/chat/completions", json.dumps(payload), headers)
            response = conn.getresponse()
            return response.status, json.load(response)
        finally:
            conn.close()

    def test_model_routing(self):
        status, response = self.request()
        self.assertEqual(status, 200)
        self.assertEqual([entry["id"] for entry in response["data"]], ["codex-local", *audio_backend.MODELS])
        with patch.object(server, "complete", return_value=("local", "codex-fixture")) as local:
            status, response = self.request({"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual((status, response["model"]), (200, "codex-fixture"))
            local.assert_called_once()

    def test_native_messages_preserve_original_input(self):
        messages = audio_messages()
        for model in audio_backend.MODELS:
            with self.subTest(model=model), patch.object(audio_backend, "_api_key", return_value=b"test-only"):
                choice = {"message": {"role": "assistant", "content": "silence"}, "finish_reason": "length"}
                with patch.object(audio_backend, "_post", return_value=(200, json.dumps({"choices": [choice]}))) as post:
                    payload = {"model": model, "modalities": ["text"], "messages": messages}
                    status, response = self.request(dict(payload, n=1, stream=False))
                    self.assertEqual(status, 200)
                    self.assertEqual(json.loads(post.call_args.args[0]), payload)
                    self.assertEqual(response["choices"][0], dict(choice, index=0))

    def test_mp3_payload(self):
        messages = audio_messages()
        frame = b"\xff\xfb\x90\x64" + bytes(413)
        messages[-1]["content"][-1]["input_audio"] = {"format": "mp3", "data": base64.b64encode(frame).decode()}
        with patch.object(audio_backend, "_api_key", return_value=b"fixture"), patch.object(
            audio_backend, "_post", return_value=(429, b"{}")
        ) as post:
            self.assertEqual(self.request({"model": "gpt-audio-1.5", "messages": messages})[0], 429)
            self.assertEqual(json.loads(post.call_args.args[0])["messages"], messages)

    def test_empty_final_transcript_is_valid_for_silence(self):
        for content, refusal, reason, expected in [
            ("", None, "stop", 200), ("  ", None, "stop", 200),
            ("", None, "length", 502), ("", "fixture", "stop", 502),
        ]:
            with self.subTest(content=content, refusal=refusal, reason=reason):
                message = {"role": "assistant", "content": content, "refusal": refusal}
                body = json.dumps({"choices": [{"message": message, "finish_reason": reason}]})
                with patch.object(audio_backend, "_api_key", return_value=b"test-only"), patch.object(
                    audio_backend, "_post", return_value=(200, body)
                ):
                    status, result = self.request({"model": "gpt-audio-1.5", "messages": audio_messages()})
                    self.assertEqual(status, expected)
                    if status == 200:
                        self.assertEqual(result["choices"][0]["message"]["content"], content)

    def test_incompatible_requests_rejected_before_key_lookup(self):
        payload = {"model": "gpt-audio-1.5", "messages": audio_messages()}
        invalid = [
            dict(payload, modalities=["audio"]), dict(payload, n=2), dict(payload, stream=True),
            dict(payload, audio={"format": "wav"}), dict(payload, temperature=1),
            dict(payload, messages=[{"role": "user", "content": [{"type": "image_url"}]}]),
            dict(payload, messages=[dict(payload["messages"][-1], role="assistant")]),
        ]
        for kind, data in [("mp3", "wrong!"), ("wav", "YWJj"), ("ogg", "YWJj")]:
            part = {"type": "input_audio", "input_audio": {"format": kind, "data": data}}
            invalid.append(dict(payload, messages=[{"role": "user", "content": [part]}]))
        with patch.object(audio_backend, "_api_key") as key:
            for request in invalid:
                with self.subTest(fields=tuple(request)):
                    self.assertEqual(self.request(request)[0], 400)
            key.assert_not_called()

    def test_errors_do_not_echo_provider_body(self):
        cases = [
            (429, "insufficient_quota", 429, "insufficient_quota"),
            (401, "invalid_api_key", 502, "invalid_api_key"),
            (403, "unsupported_country_region_territory", 502, "unsupported_country_region_territory"),
            (408, "arbitrary-secret", 504, None),
            (404, "model_not_found", 502, "model_not_found"),
            (302, "arbitrary-secret", 502, None),
            (200, "arbitrary-secret", 502, "invalid_upstream_response"),
        ]
        for upstream, code, expected, expected_code in cases:
            with self.subTest(upstream=upstream), patch.object(audio_backend, "_api_key", return_value=b"test-only"):
                body = json.dumps({"error": {"code": code, "message": "arbitrary-secret"}})
                with patch.object(audio_backend, "_post", return_value=(upstream, body)):
                    status, response = self.request({"model": "gpt-audio", "messages": audio_messages()})
                    self.assertEqual(status, expected)
                    self.assertEqual(response["error"]["upstream_status"], upstream)
                    self.assertEqual(response["error"].get("code"), expected_code)
                    self.assertNotIn("arbitrary-secret", json.dumps(response))

    def test_credit_balance_exhausted(self):
        body = json.dumps({"error": {"type": "insufficient_quota", "code": "credit_balance_exhausted",
                                     "message": "private upstream details"}})
        with patch.object(audio_backend, "_api_key", return_value=b"test-only"), patch.object(
            audio_backend, "_post", return_value=(429, body)
        ):
            status, response = self.request({"model": "gpt-audio-1.5", "messages": audio_messages()})
        self.assertEqual(status, 429)
        self.assertEqual(response["error"]["upstream_status"], 429)
        self.assertEqual(response["error"]["code"], "credit_balance_exhausted")
        self.assertNotIn("private upstream details", json.dumps(response))

    def test_key_file_and_missing_configuration(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            path = Path(directory, "key")
            with patch.object(audio_backend, "KEY_FILE", path):
                status, response = self.request({"model": "gpt-audio", "messages": audio_messages()})
                self.assertEqual((status, response["error"]["code"]), (503, "openai_api_key_unavailable"))
                path.write_bytes(b"test-only\n")
                path.chmod(0o644)
                with self.assertRaises(audio_backend.AudioError):
                    audio_backend._api_key()
                path.chmod(0o600)
                self.assertEqual(audio_backend._api_key(), b"test-only")
                with patch.dict(os.environ, {"OPENAI_API_KEY": "env-only"}):
                    self.assertEqual(audio_backend._api_key(), b"env-only")

    def test_curl_transport_with_loopback_upstream(self):
        received = []

        class Upstream(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append((self.path, self.headers.get("Authorization"),
                                 self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(302)
                self.send_header("Location", "/must-not-follow")
                self.end_headers()
                self.wfile.write(b"fixture")

            def log_message(self, *args):
                pass

        run_curl = subprocess.run
        with HTTPServer(("127.0.0.1", 0), Upstream) as upstream:
            thread = Thread(target=upstream.serve_forever, daemon=True)
            thread.start()
            try:
                def loopback(command, **kwargs):
                    self.assertEqual(command[-1], audio_backend.ENDPOINT)
                    self.assertEqual(command[command.index("--proto") + 1], "=https")
                    self.assertNotIn("test-only", str(command))
                    self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
                    command[command.index("--proto") + 1] = "=http"
                    command[-1] = f"http://127.0.0.1:{upstream.server_port}/v1/chat/completions"
                    kwargs["env"] = {}
                    return run_curl(command, **kwargs)

                with patch.object(audio_backend.subprocess, "run", side_effect=loopback):
                    self.assertEqual(audio_backend._post(b"fixture-body", b"test-only"), (302, b"fixture"))
                self.assertEqual(received, [("/v1/chat/completions", "Bearer test-only", b"fixture-body")])
            finally:
                upstream.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
