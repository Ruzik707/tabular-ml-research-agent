"""Рассуждения LLM и отчёт о решениях: python -m unittest tests.test_llm_report"""

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_llm import LLM  # noqa: E402
from agent_llm_report import build, write  # noqa: E402


class Server:
    """Отвечает заранее заданными (код, тело) и запоминает запросы."""

    def __init__(self, replies):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                code, payload = replies[len(outer.requests) - 1]
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def close(self):
        self.http.shutdown()
        self.http.server_close()


def openai(content, **message):
    return 200, {"choices": [{"message": {"content": content, **message}, "finish_reason": "stop"}],
                 "usage": {"total_tokens": 5}}


def ollama(content, **message):
    return 200, {"message": {"content": content, **message}, "done_reason": "stop"}


class ThinkTest(unittest.TestCase):
    def ask(self, replies, provider="openai", think="1"):
        server = Server(replies)
        self.addCleanup(server.close)
        env = {"OPENAI_MODEL": "m", "OPENAI_BASE_URL": server.url, "AUTOML_PROVIDER": provider, "AGENT_THINK": think}
        with mock.patch.dict(os.environ, env):
            for k in ("OPENAI_API_KEY", "AGENT_EXTRA_BODY"):
                os.environ.pop(k, None)
            llm = LLM(timeout=10)
        return llm, llm.chat([{"role": "user", "content": "q"}]), server.requests

    def test_off_by_default_body_unchanged(self):
        _, text, reqs = self.ask([openai("{}")], think="0")
        self.assertEqual((text, reqs[0]["reasoning"], reqs[0]["max_tokens"]), ("{}", {"enabled": False}, 8192))
        _, _, reqs = self.ask([ollama("{}")], "ollama", think="0")
        self.assertEqual((reqs[0]["think"], reqs[0]["options"]["num_predict"], reqs[0]["options"]["num_ctx"]),
                         (False, 4000, 16384))

    def test_reasoning_fields(self):
        for reply, provider in [(openai("{}", reasoning="мысль"), "openai"),
                                (openai("{}", reasoning_content="мысль"), "openai"),
                                (openai("<think>мысль</think>{}"), "openai"),
                                (ollama("{}", thinking="мысль"), "ollama")]:
            llm, _, _ = self.ask([reply], provider)
            self.assertEqual(llm.last_reasoning, "мысль")

    def test_empty_answer_is_retried_without_thinking(self):
        llm, text, reqs = self.ask([openai("", reasoning="долго"), openai("{}")])
        self.assertEqual((text, llm.last_reasoning), ("{}", "долго"))
        self.assertEqual((reqs[1]["reasoning"], reqs[1]["max_tokens"]), ({"enabled": False}, 8192))
        llm, text, reqs = self.ask([ollama("", thinking="долго"), ollama("{}")], "ollama")
        self.assertEqual((text, reqs[1]["think"], llm.last_reasoning), ("{}", False, "долго"))

    def test_model_without_thinking(self):
        llm, text, _ = self.ask([(400, {"error": "model does not support thinking"}), ollama("{}")], "ollama")
        self.assertEqual((text, llm.think), ("{}", False))


class ReportTest(unittest.TestCase):
    def make(self, report=True):
        run = Path(self.enterContext(tempfile.TemporaryDirectory()))
        calls = [{"call": 1, "seconds": 1, "reasoning": "думаю ```код``` дальше",
                  "request": json.dumps({"host_findings": ["факт А"], "best": {"id": "exp_001", "score": 0.5}})},
                 {"call": 2, "response": "поздний ответ"}]
        specs = [{"hypothesis": f"гипотеза {i}", "spec": {}} for i in range(4)]
        journal = [
            {"id": "exp_001", "source": "host", "status": "ok", "score": 0.5},
            {"round": 1, "researcher": "llm", "analysis": "анализ", "experiments": specs, "llm_calls": [1]},
            {"id": "exp_002", "source": "llm", "status": "ok", "score": 0.7, "verdict": "улучшение — новая лучшая модель",
             "best_before": {"id": "exp_001", "score": 0.5}, "proposal": {"round": 1, "index": 0}},
            {"id": "exp_003", "source": "llm", "status": "error", "error": "нет столбца",
             "proposal": {"round": 1, "index": 1}},
            {"round": 1, "skipped": [{"index": 2, "reason": "лимит раунда"}]}]
        for name, rows in (("llm_calls.jsonl", calls), ("experiments.jsonl", journal)):
            (run / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n{"обор', encoding="utf-8")
        if report:
            (run / "report.json").write_text(json.dumps({"best": {"id": "exp_002", "score": 0.7},
                                                         "final_members": ["exp_002"]}), encoding="utf-8")
        return run

    def test_links_and_reasons(self):
        text = write(self.make()).read_text(encoding="utf-8")
        for part in ("факт А", "думаю", "0.5 (exp_001) → 0.7", "нет столбца", "не запускалось — лимит раунда",
                     "причина не записана", "| llm | 2 | 1 | 1 | 1 |", "**exp_002** (источник: llm", "Вызовы без раунда"):
            self.assertIn(part, text)
        self.assertIn("````\nдумаю", text)  # тройные кавычки в рассуждениях не ломают разметку

    def test_interrupted_and_empty(self):
        self.assertIn("Запуск не завершён", build(self.make(report=False)))
        self.assertIn("Запуск не завершён", build(Path(self.enterContext(tempfile.TemporaryDirectory()))))


if __name__ == "__main__":
    unittest.main()
