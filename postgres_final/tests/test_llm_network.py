"""Сбои соединения с LLM: python -m unittest tests.test_llm_network"""

import os
import socket
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_llm import LLM, LLMError  # noqa: E402

OK = b'{"choices": [{"message": {"content": "{}"}}], "usage": {"total_tokens": 1}}'


def http(body, length=None):
    return b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (length or len(body), body)


class NetworkTest(unittest.TestCase):
    def chat(self, replies):
        """replies — сырые байты ответа на каждое соединение; пустые байты = обрыв без ответа."""
        server = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(server.close)

        def serve():
            for reply in replies:
                conn, _ = server.accept()
                data = b""
                while b"\r\n\r\n" not in data:  # дочитываем запрос целиком, иначе закрытие сбросит и наш ответ
                    data += conn.recv(65536)
                head, _, body = data.partition(b"\r\n\r\n")
                size = next(int(x.split(b":")[1]) for x in head.split(b"\r\n") if x.lower().startswith(b"content-length"))
                while len(body) < size:
                    body += conn.recv(65536)
                conn.sendall(reply)
                conn.close()

        threading.Thread(target=serve, daemon=True).start()
        env = {"OPENAI_MODEL": "m", "OPENAI_BASE_URL": f"http://127.0.0.1:{server.getsockname()[1]}",
               "AUTOML_PROVIDER": "openai"}
        with mock.patch.dict(os.environ, env), mock.patch("agent_llm.time.sleep"):
            for k in ("OPENAI_API_KEY", "AGENT_STRUCTURED"):
                os.environ.pop(k, None)
            return LLM(timeout=5).chat([{"role": "user", "content": "q"}], schema={"type": "object"})

    def test_retry_after_bad_connection(self):
        for bad in (b"", http(b"{", 500), http(b"not json"), http(b'{"choices": []}'), http(b"[]")):
            self.assertEqual(self.chat([bad, http(OK)]), "{}")

    def test_permanent_failure_is_llm_error(self):
        with self.assertRaises(LLMError):
            self.chat([b"", b"", b""])

    def test_schema_is_off_for_api_by_default(self):
        with mock.patch.dict(os.environ, {"AUTOML_PROVIDER": "openai"}):
            os.environ.pop("AGENT_STRUCTURED", None)
            self.assertFalse(LLM().structured)
        with mock.patch.dict(os.environ, {"AUTOML_PROVIDER": "ollama"}):
            os.environ.pop("AGENT_STRUCTURED", None)
            self.assertTrue(LLM().structured)


if __name__ == "__main__":
    unittest.main()
