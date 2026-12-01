"""Small private web entry point for the original Cardinal session."""

from collections import OrderedDict
from base64 import b64encode
from functools import lru_cache
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
from secrets import compare_digest, token_urlsafe

from cs329z_hw1.adapters import run_agent_session
from cs329z_hw1.agent.cardinal_tools import session_tools
from cs329z_hw1.data import DOCS_DIR, EMAILS_PATH
from cs329z_hw1.llm import LM
from cs329z_hw1.types import AgentConfig


PAGE = Path(__file__).with_name("index.html").read_bytes()
SESSIONS = OrderedDict()


@lru_cache(maxsize=1)
def archive_tools():
    # Share the read-only BM25 index across sessions in this single-threaded server.
    lm = LM(cache=False, tag="private-web/archive")
    enabled = set()
    if EMAILS_PATH.is_file():
        enabled.update({"search_emails", "read_email", "email_qa", "daily_digest"})
    if any(DOCS_DIR.glob("*.md")):
        enabled.update({"search_docs", "read_doc"})
    return tuple(tool for tool in session_tools(lm, None, AgentConfig()) if tool.name in enabled)


def new_session():
    if not os.environ.get("LUMEN_API_KEY") or not (
        os.environ.get("LUMEN_MODEL") or os.environ.get("LUMEN_GRADING_MODEL")
    ):
        raise RuntimeError("Lumen is not configured")
    lm = LM(cache=False, tag="private-web")
    config = AgentConfig(max_turns=6, token_budget=32_000)
    return run_agent_session(lm, list(archive_tools()), config)


class Handler(BaseHTTPRequestHandler):
    def authorized(self):
        password = os.environ.get("CARDINAL_WEB_PASSWORD")
        if not password and not os.environ.get("RENDER"):
            return True
        expected = b"Basic " + b64encode(f"cardinal:{password}".encode())
        provided = self.headers.get("Authorization", "").encode()
        if password and compare_digest(provided, expected):
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Cardinal"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def send_bytes(self, status, body, content_type, cookie=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if cookie:
            self.send_header("Set-Cookie", f"cardinal={cookie}; Path=/; HttpOnly; SameSite=Strict"
                             + ("; Secure" if os.environ.get("SPACE_ID") or os.environ.get("RENDER") else ""))
        self.end_headers()
        self.wfile.write(body)

    def reply(self, status, payload, cookie=None):
        self.send_bytes(status, json.dumps(payload).encode(), "application/json", cookie)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"ok": True})
        elif not self.authorized():
            return
        elif self.path == "/":
            self.send_bytes(200, PAGE, "text/html; charset=utf-8")
        else:
            self.reply(404, {"error": "Not found."})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/chat":
            self.reply(404, {"error": "Not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(415, {"error": "Expected JSON."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                raise ValueError("Invalid length")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Expected an object")
            message = payload.get("message")
            if not isinstance(message, str) or not 0 < len(message.strip()) <= 2000:
                raise ValueError("Invalid message")
        except (ValueError, UnicodeError):
            self.reply(400, {"error": "Enter a message between 1 and 2,000 characters."})
            return

        cookies = SimpleCookie()
        cookies.load(self.headers.get("Cookie", ""))
        current = cookies.get("cardinal")
        session_id = current.value if current else None
        if payload.get("restart") is True:
            SESSIONS.pop(session_id, None)
        try:
            if session_id not in SESSIONS:
                session_id = token_urlsafe(32)
                SESSIONS[session_id] = (new_session(), 0)
                if len(SESSIONS) > 16:
                    SESSIONS.popitem(last=False)
            session, turns = SESSIONS[session_id]
            if turns >= 12:
                self.reply(409, {"error": "Start a new conversation to continue."})
                return
            SESSIONS[session_id] = (session, turns + 1)
            SESSIONS.move_to_end(session_id)
            result = session.send(message.strip())
        except Exception:
            SESSIONS.pop(session_id, None)
            self.reply(503, {"error": "The agent is unavailable. Check the model configuration."})
            return
        self.reply(200, {"text": result.text, "status": result.status}, session_id)


if __name__ == "__main__":
    host = os.environ.get("CARDINAL_HOST", "127.0.0.1")
    HTTPServer((host, int(os.environ.get("PORT", "7860"))), Handler).serve_forever()
