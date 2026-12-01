"""Assemble the standard Cardinal tools for an agent session."""

import json
from functools import cached_property, partial

from cs329z_hw1 import data
from cs329z_hw1.agent.memory import MemoryStore
from cs329z_hw1.agent.terminal import run_terminal
from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.pipelines.bm25 import BM25Index, build_index, search
from cs329z_hw1.pipelines.daily_digest import summarize_day
from cs329z_hw1.pipelines.docs import DocIndex, build_doc_index, read_doc, revision_notes, search_docs
from cs329z_hw1.pipelines.email_qa import answer_question
from cs329z_hw1.types import AgentConfig, Email, LMCallable, ToolSpec


class _EmailTools:
    def __init__(self, lm: LMCallable) -> None:
        self._lm = lm

    @cached_property
    def archive(self) -> list[Email]:
        return data.load_emails()

    @cached_property
    def index(self) -> BM25Index:
        return build_index([data.email_text(email) for email in self.archive])

    @cached_property
    def by_id(self) -> dict[str, Email]:
        return {email["id"]: email for email in self.archive}

    def _search(self, query: str, k: int) -> list[Email]:
        return [self.archive[doc_id] for doc_id, _ in search(self.index, query, k)]

    def search_emails(self, query: str, k: int = 5) -> str:
        hits = [
            {"email_id": email["id"], "date": email["date"], "subject": email["subject"],
             "snippet": email["body"][:320]}
            for email in self._search(query, k)
        ]
        return json.dumps(hits, ensure_ascii=False)

    def read_email(self, email_id: str) -> str:
        email = self.by_id.get(email_id)
        if email is None:
            raise LookupError(f"Unknown email ID: {email_id}")
        return json.dumps(email, ensure_ascii=False)

    def email_qa(self, question: str) -> str:
        return json.dumps(answer_question(question, self._search, self._lm), ensure_ascii=False)

    def daily_digest(self, date: str) -> str:
        return summarize_day(data.emails_on(date), self._lm)


class _DocTools:
    def __init__(self, *, revisions: bool = True, documents: list[dict] | None = None) -> None:
        self._revisions = revisions
        self._documents = documents

    @cached_property
    def index(self) -> DocIndex:
        return build_doc_index(data.load_docs() if self._documents is None else self._documents)

    def search(self, query: str, k: int = 5) -> str:
        return json.dumps(search_docs(self.index, query, k), ensure_ascii=False)

    def read(self, doc_id: str, start_line: int = 1) -> str:
        window = read_doc(self.index, doc_id, start_line)
        updates = revision_notes(self.index, window) if self._revisions else []
        note = (
            "Check these linked revisions for changes to the relevant rule:\n"
            + "\n".join(updates) + "\n\n"
            if updates else ""
        )
        return (
            f"{doc_id}, lines {start_line}–{window['end_line']} of {window['total_lines']}\n"
            f"{note}{window['text']}"
        )


def _unavailable(name: str):
    def unavailable(**kwargs: object) -> str:
        raise NotImplementedError(f"{name} is not available in this session.")

    return unavailable


_DESCRIPTIONS = {
    "search_emails": "Find archived emails by keyword. Returns IDs, dates, subjects, and snippets.",
    "read_email": "Read the full archived email for an email ID returned by search.",
    "email_qa": "Answer a question using the email archive and cite supporting email IDs.",
    "daily_digest": "Summarize archived emails for one UTC date and highlight urgent items.",
    "search_docs": (
        "Search Cardinal Energy documents for company policies, facts, and updates. "
        "Use distinctive keywords. Results include quoted snippets and starting line numbers. "
        "For policy questions, search the specific rule and look for updates, amendments, or "
        "memos that replace it. If a follow-up asks about a different rule, search that rule "
        "again, even for the same trip or policy. Carry forward the user's applicable date. "
        "Compare relevant sources by scope and effective date, and apply an update only to "
        "the rule it replaces and the period it covers. Cite the applicable source."
    ),
    "read_doc": (
        "Read a window of a document from a one-based line number. "
        "Start near the matching line. If the passage points to an appendix or revision "
        "section in the same document, read that section. Search for a separately issued update."
    ),
    "run_terminal": (
        "Run a sandboxed command in the configured workspace. Use it to count, filter, "
        "or aggregate the local emails.jsonl archive. Use python3 for JSON Lines, "
        "and print only the needed result. Long output is shown as a head-and-tail preview "
        "(at most 4,800 characters across stdout and stderr, possibly less). "
        "An omission marker only limits the preview. Use the exit code to check whether "
        "the command succeeded. If the requested count is already visible, report it. "
        "Do not re-read an entire list in chunks just to see it. For a specific line, "
        "read only that line. If the user needs the full list delivered, save it in "
        "the workspace and report the file path and line count."
    ),
    "remember": "Save a fact to persistent memory.",
    "recall": "Look up facts in persistent memory.",
    "ask_user": "Ask the user a focused question when a required detail is missing.",
}

_MEMORY_DESCRIPTIONS = {
    "remember": (
        "Save a durable fact the user states for future conversations, such as their team, "
        "long-term preferences, personal reference codes, or what their shorthand means. "
        "When the user corrects a single-valued field, save only its new value as "
        "\"The user's <field> is <value>.\" Use the same field name for the correction. "
        "Store only facts stated by the user. "
        "When the user explicitly asks you to remember something for later, call this tool "
        "before replying. Confirm it was saved only after the tool reports success."
    ),
    "recall": (
        "Search facts from previous conversations. Use this before answering questions that "
        "depend on the user's identity, team, preferences, reference codes, or ambiguous "
        "personal shorthand such as 'my team' or 'the spec'. Search for the missing detail "
        "using short keywords. If facts conflict, prefer the newest applicable statement."
    ),
}


def session_tools(lm: LMCallable, tools: list[ToolSpec] | None, config: AgentConfig) -> list[ToolSpec]:
    """Build default specs or add the configured user and memory tools."""
    email_tools = _EmailTools(lm if config.aux_lm is None else config.aux_lm)
    doc_tools = _DocTools()
    handlers = {
        "search_emails": email_tools.search_emails,
        "read_email": email_tools.read_email,
        "email_qa": email_tools.email_qa,
        "daily_digest": email_tools.daily_digest,
        "search_docs": doc_tools.search,
        "read_doc": doc_tools.read,
        "run_terminal": partial(run_terminal, config=config),
    }
    if config.user is not None:
        handlers["ask_user"] = config.user.ask
    descriptions = _DESCRIPTIONS
    if config.memory_dir is not None:
        memory = MemoryStore(config.memory_dir)
        handlers.update(remember=memory.remember, recall=memory.recall)
        descriptions = _DESCRIPTIONS | _MEMORY_DESCRIPTIONS

    if tools is None:
        selected = []
        names = CARDINAL_TOOLS
    else:
        selected = list(tools)
        names = []
        if config.user is not None:
            names.append("ask_user")
        if config.memory_dir is not None:
            names.extend(("remember", "recall"))

    registered = {tool.name for tool in selected}
    for name in names:
        if name not in registered:
            handler = handlers.get(name) or _unavailable(name)
            selected.append(cardinal_spec(name, descriptions[name], handler))
    return selected
