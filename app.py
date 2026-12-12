"""Small private web entry point for the original Cardinal session."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from base64 import b64encode, urlsafe_b64encode
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
from secrets import compare_digest, token_urlsafe
from time import monotonic
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, build_opener

from outlook import NoRedirect, outlook_tools

from cs329z_hw1.adapters import run_agent_session
from cs329z_hw1.agent.cardinal_tools import session_tools
from cs329z_hw1.data import DOCS_DIR, EMAILS_PATH
from cs329z_hw1.llm import LM
from cs329z_hw1.types import AgentConfig


PAGE = Path(__file__).with_name("index.html").read_bytes()
SESSIONS = OrderedDict()
MAILBOXES = OrderedDict()
WARMUP = ThreadPoolExecutor(max_workers=1)
PENDING = OrderedDict()
MICROSOFT = "https://login.microsoftonline.com/common/oauth2/v2.0/"
MAIL_SCOPE = "https://graph.microsoft.com/Mail.Read"
REDIRECT = "https://cardinal-agent-deploy.onrender.com/outlook/callback"
STEP_NAMES = {
    "list_inbox": "List inbox emails",
    "model": "Model call",
    "search_emails": "Search emails",
    "read_email": "Read email",
    "email_qa": "Answer from emails",
    "daily_digest": "Generate daily digest",
    "search_docs": "Search documents",
    "read_doc": "Read document",
    "outlook_fetch": "Fetch Outlook inbox messages",
    "digest_summary": "Classify emails and write summary",
}
TODAY_DIGEST = re.compile(
    r"(?:请\s*)?(?:(?:给我|帮我|为我)\s*)?(?:生成\s*)?(?:一份\s*)?"
    r"(?:我(?:的)?\s*)?(?:今天(?:的)?\s*)?(?:邮件\s*)?(?:每日\s*)?(?:邮件\s*)?"
    r"(?:摘要|总结)|"
    r"(?:请\s*)?(?:(?:帮我|给我|为我)\s*)?(?:摘要|总结)\s*(?:我\s*)?(?:今天(?:的)?\s*)?(?:我的\s*)?邮件|"
    r"(?:please\s+)?(?:(?:give me|generate|show me)\s+)?(?:a\s+|my\s+)?"
    r"(?:today['’]s\s+)?(?:daily\s+)?(?:email\s+)?digest",
    re.IGNORECASE,
)


def outlook_configured():
    return bool(os.environ.get("OUTLOOK_CLIENT_ID") and os.environ.get("OUTLOOK_CLIENT_SECRET"))


def digest_date_context(today):
    return (
        f"Today is {today} in UTC, according to the server clock. "
        f"For today's daily digest, call daily_digest with date {today}. "
        "Respect explicit dates. In your answer, use the date from the tool result and label it UTC. "
        "If the user asks what emails were received or included in the digest, use list_inbox when available. "
        "Use the digest's date if it appears in the conversation; otherwise use today's UTC date."
    )


def remember(records, key, value):
    records[key] = value
    records.move_to_end(key)
    if len(records) > 16:
        records.popitem(last=False)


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


def new_session(mailbox=None):
    if not os.environ.get("LUMEN_API_KEY") or not (
        os.environ.get("LUMEN_MODEL") or os.environ.get("LUMEN_GRADING_MODEL")
    ):
        raise RuntimeError("Lumen is not configured")
    lm = LM(cache=False, tag="private-web")
    config = AgentConfig(max_turns=8 if mailbox else 6, token_budget=32_000)
    tools = outlook_tools(lambda: mailbox[0], mailbox[2], digest_cache=mailbox[3]) if mailbox else (
        [] if outlook_configured() else list(archive_tools())
    )
    return run_agent_session(lm, tools, config)


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        # Authorization codes and state values must not appear in app logs.
        self.log_message("%s %s %s", self.command, urlsplit(self.path).path, code)

    def cookie(self, name):
        cookies = SimpleCookie()
        cookies.load(self.headers.get("Cookie", ""))
        return cookies[name].value if name in cookies else None

    def mailbox(self):
        key = self.cookie("outlook")
        entry = MAILBOXES.get(key)
        if entry and entry[1] <= monotonic():
            MAILBOXES.pop(key, None)
            return None
        return entry

    def redirect(self, location, cookie=None):
        self.send_response(303)
        self.send_header("Location", location)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        if cookie:
            self.send_header("Set-Cookie", cookie + "; Path=/; HttpOnly; Secure; SameSite=Lax")
        self.end_headers()

    def connect_outlook(self):
        if not outlook_configured():
            self.reply(503, {"error": "Outlook integration has not been configured."})
            return
        state, verifier = token_urlsafe(32), token_urlsafe(48)
        remember(PENDING, state, (verifier, monotonic() + 300))
        params = {
            "client_id": os.environ["OUTLOOK_CLIENT_ID"],
            "redirect_uri": REDIRECT,
            "response_type": "code",
            "scope": MAIL_SCOPE,
            "state": state,
            "code_challenge": urlsafe_b64encode(sha256(verifier.encode()).digest()).decode().rstrip("="),
            "code_challenge_method": "S256",
            "prompt": "select_account",
        }
        self.redirect(MICROSOFT + "authorize?" + urlencode(params), f"outlook_state={state}; Max-Age=300")

    def outlook_callback(self, query):
        state = self.cookie("outlook_state")
        params = parse_qs(query)
        supplied = params.get("state", [""])[0]
        pending = PENDING.pop(state, None) if state and compare_digest(state, supplied) else None
        code = params.get("code", [""])[0]
        if not pending or pending[1] <= monotonic() or not code:
            self.redirect("/?outlook=failed")
            return
        try:
            request = Request(MICROSOFT + "token", data=urlencode({
                "grant_type": "authorization_code",
                "client_id": os.environ["OUTLOOK_CLIENT_ID"],
                "client_secret": os.environ["OUTLOOK_CLIENT_SECRET"],
                "code": code,
                "redirect_uri": REDIRECT,
                "scope": MAIL_SCOPE,
                "code_verifier": pending[0],
            }).encode())
            with build_opener(NoRedirect()).open(request, timeout=15) as response:
                result = json.load(response)
            token, lifetime = result["access_token"], int(result["expires_in"])
        except (OSError, ValueError, KeyError, TypeError):
            self.redirect("/?outlook=failed")
            return
        MAILBOXES.pop(self.cookie("outlook"), None)
        SESSIONS.pop(self.cookie("cardinal"), None)
        key = token_urlsafe(32)
        # Never share extracted facts or the digest client across Outlook logins.
        digest_lm = LM(cache=False, tag="private-web/outlook-digest")
        # No inference or inbox access. The first request retries failed initialization.
        WARMUP.submit(digest_lm.prepare_client)
        remember(MAILBOXES, key, (token, monotonic() + lifetime, digest_lm, {}))
        self.redirect("/", f"outlook={key}; Max-Age={lifetime}")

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

    def start_stream(self, cookie=None):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store, no-transform")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        if cookie:
            self.send_header("Set-Cookie", f"cardinal={cookie}; Path=/; HttpOnly; SameSite=Strict"
                             + ("; Secure" if os.environ.get("SPACE_ID") or os.environ.get("RENDER") else ""))
        self.end_headers()
        self.close_connection = True

    def stream_event(self, event):
        self.wfile.write(json.dumps(event).encode() + b"\n")
        self.wfile.flush()

    def stream_step(self, name, status, turn=None):
        self.stream_event({
            "type": "step", "label": STEP_NAMES.get(name, "Tool call"),
            "status": status, "turn": turn,
        })

    def stream_tool_result(self, call, result, turn):
        label = STEP_NAMES.get(call.name, "Tool call")
        details = []
        if call.name == "search_emails" and isinstance(call.args.get("query"), str):
            details.append("Query: " + call.args["query"][:200])
        if call.name == "daily_digest" and isinstance(call.args.get("date"), str):
            details.append("Date: " + call.args["date"][:10])
        if result.status == "ok":
            if call.name in {"search_emails", "read_email"}:
                try:
                    data = json.loads(result.content)
                except (ValueError, TypeError):
                    data = None
                if call.name == "search_emails" and isinstance(data, list):
                    details.append(f"Returned {len(data)} email(s)")
                    details.extend(str(item.get("subject") or "(No subject)")[:120]
                                   for item in data[:3] if isinstance(item, dict))
                if call.name == "read_email" and isinstance(data, dict):
                    details.append("Subject: " + str(data.get("subject") or "(No subject)")[:120])
                    if data.get("truncated"):
                        details.append("Body preview was truncated.")
            elif call.name == "daily_digest" and result.content.startswith("Outlook inbox"):
                details.append(result.content.splitlines()[0][:240])
        if details:
            self.stream_event({"type": "tool_detail", "turn": turn, "label": label, "details": details})

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/health":
            self.reply(200, {"ok": True, "digest_version": "stream-v1"})
        elif not self.authorized():
            return
        elif url.path == "/":
            self.send_bytes(200, PAGE, "text/html; charset=utf-8")
        elif url.path == "/outlook/connect":
            self.connect_outlook()
        elif url.path == "/outlook/callback":
            self.outlook_callback(url.query)
        elif url.path == "/outlook/status":
            mailbox = self.mailbox()
            history_scope = sha256(("history:" + self.cookie("outlook")).encode()).hexdigest() if mailbox else None
            self.reply(200, {"configured": outlook_configured(), "connected": bool(mailbox),
                             "history_scope": history_scope})
        else:
            self.reply(404, {"error": "Not found."})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path not in {"/chat", "/outlook/disconnect"}:
            self.reply(404, {"error": "Not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(415, {"error": "Expected JSON."})
            return
        if self.path == "/outlook/disconnect":
            MAILBOXES.pop(self.cookie("outlook"), None)
            SESSIONS.pop(self.cookie("cardinal"), None)
            self.reply(200, {"connected": False})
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

        session_id = self.cookie("cardinal")
        mailbox = self.mailbox()
        if not mailbox:
            self.reply(409, {"error": "Connect Outlook before sending.", "code": "outlook_required",
                             "configured": outlook_configured()})
            return
        mailbox_key = self.cookie("outlook")
        if payload.get("restart") is True:
            SESSIONS.pop(session_id, None)
        today = datetime.now(timezone.utc).date().isoformat()
        if TODAY_DIGEST.fullmatch(message.strip().rstrip("。.!！?？").strip()):
            self.chat_digest(mailbox, today)
            return
        streaming = False
        try:
            if session_id in SESSIONS and SESSIONS[session_id][2] != mailbox_key:
                SESSIONS.pop(session_id)
            if session_id not in SESSIONS:
                session_id = token_urlsafe(32)
                remember(SESSIONS, session_id, (new_session(mailbox), 0, mailbox_key))
            session, turns, _ = SESSIONS[session_id]
            if turns >= 12:
                self.reply(409, {"error": "Start a new conversation to continue."})
                return
            remember(SESSIONS, session_id, (session, turns + 1, mailbox_key))
            start = len(session.transcript)
            date_context = digest_date_context(today)
            if self.headers.get("Accept") == "application/x-ndjson":
                self.start_stream(session_id)
                streaming = True
                result = session.send(
                    message.strip(), on_step=self.stream_step, on_tool_result=self.stream_tool_result,
                    reserve_answer_turn=bool(mailbox), system_context=date_context,
                )
            else:
                result = session.send(
                    message.strip(), reserve_answer_turn=bool(mailbox), system_context=date_context,
                )
        except (BrokenPipeError, ConnectionResetError):
            SESSIONS.pop(session_id, None)
            return
        except Exception:
            SESSIONS.pop(session_id, None)
            error = {"error": "The agent is unavailable. Check the model configuration."}
            if streaming:
                self.stream_event({"type": "error", **error})
            else:
                self.reply(503, error)
            return
        text = result.text
        if result.status == "max_turns" and mailbox:
            events = result.transcript[start:]
            calls = sum(event["type"] == "assistant" for event in events)
            observations = sum(event["type"] == "tool_result" for event in events)
            text = (
                f"Chat stopped after {calls} model calls and {observations} tool results. "
                "For a specific question, include an email subject, reference number, or date."
            )
        answer = {"text": text, "status": result.status}
        if streaming:
            self.stream_event({"type": "result", **answer})
        else:
            self.reply(200, answer, session_id)

    def chat_digest(self, mailbox, today):
        if not mailbox:
            self.reply(409, {"error": "Connect Outlook to generate a digest."})
            return
        streaming = self.headers.get("Accept") == "application/x-ndjson"
        if streaming:
            self.start_stream()
        try:
            tools = outlook_tools(lambda: mailbox[0], mailbox[2], digest_cache=mailbox[3],
                                  on_digest=self.stream_event if streaming else None,
                                  on_step=self.stream_step if streaming else None)
            digest = next(tool for tool in tools if tool.name == "daily_digest")
            text = digest.fn(date=today)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            error = {"error": "Could not generate the digest. Check Outlook and model configuration."}
            if streaming:
                self.stream_event({"type": "error", **error})
            else:
                self.reply(503, error)
            return
        answer = {"text": text, "status": "done", "preserve_session": True}
        if streaming:
            self.stream_event({"type": "result", **answer})
        else:
            self.reply(200, answer)

if __name__ == "__main__":
    host = os.environ.get("CARDINAL_HOST", "127.0.0.1")
    HTTPServer((host, int(os.environ.get("PORT", "7860"))), Handler).serve_forever()
