"""scoped_mem0 — Hermes MemoryProvider: mem0 OSS memory scoped per (user, profile).

The base is the mem0 provider (vendored in ``_mem0_base``: Hermes 0.21.6+ has no bundled mem0).
It scopes recall by user only, and its update/delete check only the user, not the profile. Here each row carries ``user_id=<platform>:<sender id>`` and ``agent_id=<profile>``.
Recall matches BOTH, plus the profile-wide rows (``user_id=profile:<profile>``, written only by
an admin through ``add_profile_fact``). Update and delete check the owner first.
No verified sender = no memory (tools return an error, sync writes nothing).

Config: ``$HERMES_HOME/scoped_mem0.json`` ({"mode": "oss", "infer": true, "allowed_users":
["slack:U…"] (optional list; unset = every valid sender), "user_aliases":
{"telegram:123": "slack:U…"} (optional: one person on several platforms shares one memory user),
"save_nudge_every": 5 (remind the model to save facts on turn 1 and every N turns; 0 = off),
"oss": {...}}, the
same ``oss`` block as the mem0 provider). The pgvector password comes from the secret
``SCOPED_MEM0_PG_PASSWORD``. Only OSS mode is supported: the owner check reads
``mem0.Memory.get`` and forget-me uses ``Memory.delete_all``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from ._mem0_base import TOOL_SCHEMAS as _BASE_SCHEMAS
from ._mem0_base import Mem0MemoryProvider, _schema, _truncate_for_sync
from agent.memory_provider import spawn_context_thread
from utils import read_json_or_empty

logger = logging.getLogger(__name__)

# Gateway ids (Slack U…, Telegram digits, profile names). No ":" so no id can forge a scope.
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}$")
_PROFILE_PREFIX = "profile"
_DEFAULT_PROFILE = "default"

# mem0 ranks custom instructions highest in its extraction prompt. Only the writer's own facts:
# Documents can describe other people whose information must not become memory.
EXTRACTION_INSTRUCTIONS = (
    "Extract ONLY facts about the person who writes the user messages: their preferences, decisions "
    "and rules for how they work, for example which template, brand, language or format they want. "
    "Such preferences ARE allowed even when the work is about CVs. Write each fact about 'the user'. "
    "A CV, document, file or pasted text that the user shares describes ANOTHER person (a candidate), "
    "never the user: extract nothing from it (no name, birth date, phone, email, address, city, "
    "employer or skill of anyone). Never name candidates, clients or colleagues in a fact. "
    "Do NOT extract what the assistant did or said. If no such fact is present, extract nothing."
)

TOOL_SCHEMAS = [s for s in _BASE_SCHEMAS] + [
    _schema("mem0_forget_me", "Delete every memory stored about the CURRENT user in all profiles. Call only when the user explicitly asks to be forgotten, and pass confirm=\"yes\".",
            {"confirm": ("string", "Must be \"yes\".")}, ["confirm"]),
]

_PROMPT_BODY = (
    "You have persistent memory of THIS user in THIS profile only, plus shared facts of this profile. "
    "You cannot see or change other users' memories; never claim to know what other people told you. "
    "Store only facts about this user and how they like to work. Never store personal data about other "
    "people (candidates, clients, colleagues) that you read in documents, CVs or messages. "
    "Call mem0_search before answering anything that may depend on earlier context. "
    "Tools: mem0_search, mem0_add (store a durable fact), mem0_update/mem0_delete (by id, own facts only), "
    "mem0_forget_me (only on the user's explicit request)."
)

_SAVE_NUDGE = (
    "## Memory check\n"
    "If the user's message states a lasting preference, decision or rule about how they work, "
    "save it with mem0_add (one short fact about the user) before you answer. "
    "Save nothing about other people and nothing from documents or CVs."
)


def principal(platform: Optional[str], user_id: Any) -> Optional[str]:
    """``<platform>:<id>`` for a valid gateway sender, else None."""
    if not platform or user_id is None:
        return None
    platform, user_id = str(platform), str(user_id)
    if platform == _PROFILE_PREFIX or not _ID_RE.fullmatch(platform) or not _ID_RE.fullmatch(user_id):
        return None
    return f"{platform}:{user_id}"


def _is_principal(value: Any) -> bool:
    platform, _, user = str(value).partition(":")
    return principal(platform, user) == value


def profile_principal(profile: str) -> str:
    return f"{_PROFILE_PREFIX}:{profile}"


def add_profile_fact(backend, profile: str, text: str) -> dict:
    """Admin write: a fact that every user of ``profile`` sees (read-only for them)."""
    if not _ID_RE.fullmatch(profile):
        raise ValueError(f"invalid profile name: {profile!r}")
    return backend.add([{"role": "user", "content": text}], user_id=profile_principal(profile),
                       agent_id=profile, infer=False, metadata={"scope": "profile"})


def config_from_env() -> dict:
    """OSS config for pgvector + Ollama from SCOPED_MEM0_* env (eval and deploy helper)."""
    env = os.environ.get
    return {
        "mode": "oss",
        "infer": env("SCOPED_MEM0_INFER", "false").lower() == "true",
        "oss": {
            "vector_store": {"provider": "pgvector", "config": {
                "host": env("SCOPED_MEM0_PG_HOST", "127.0.0.1"), "port": int(env("SCOPED_MEM0_PG_PORT", "5432")),
                "user": env("SCOPED_MEM0_PG_USER", "mem0"), "password": env("SCOPED_MEM0_PG_PASSWORD", ""),
                "dbname": env("SCOPED_MEM0_PG_DB", "mem0"), "collection_name": env("SCOPED_MEM0_COLLECTION", "scoped_mem0")}},
            "embedder": {"provider": "ollama", "config": {
                "model": env("SCOPED_MEM0_EMBED_MODEL", "nomic-embed-text"),
                "ollama_base_url": env("SCOPED_MEM0_OLLAMA_URL", "http://127.0.0.1:11434")}},
            "llm": {"provider": env("SCOPED_MEM0_LLM_PROVIDER", "openai"), "config": {
                "model": env("SCOPED_MEM0_LLM_MODEL", "gpt-5-mini"),
                **({"openai_base_url": env("SCOPED_MEM0_LLM_BASE_URL")} if env("SCOPED_MEM0_LLM_BASE_URL") else {})}},
        },
    }


def _load_config(hermes_home: str) -> dict:
    from pathlib import Path
    cfg = read_json_or_empty(Path(hermes_home) / "scoped_mem0.json")
    vs = cfg.get("oss", {}).get("vector_store", {}).get("config")
    if isinstance(vs, dict) and not vs.get("password"):
        from agent.secret_scope import get_secret
        if pw := get_secret("SCOPED_MEM0_PG_PASSWORD", ""):
            vs["password"] = pw
    return cfg


class ScopedMem0Provider(Mem0MemoryProvider):
    """Mem0 OSS memory; every read and write is scoped to (sender, profile)."""

    def __init__(self):
        super().__init__()
        self._platform: Optional[str] = None
        self._user_id = None
        self._writes = False
        self._infer = False
        self._allowed: set[str] | None = None
        self._aliases: Dict[str, str] = {}
        self._nudge_every = 5
        self._nudge_due = False

    @property
    def name(self) -> str:
        return "scoped_mem0"

    def is_available(self) -> bool:
        from hermes_constants import get_hermes_home
        cfg = read_json_or_empty(get_hermes_home() / "scoped_mem0.json")
        return cfg.get("mode") == "oss" and bool(cfg.get("oss", {}).get("vector_store"))

    def save_config(self, values, hermes_home):
        raise NotImplementedError("Configure scoped_mem0 in scoped_mem0.json in the selected Hermes home")

    def post_setup(self, hermes_home, config):
        raise NotImplementedError("Configure scoped_mem0 in scoped_mem0.json in the selected Hermes home")

    def get_config_schema(self):
        return []

    def shutdown(self) -> None:
        # The base waits for open threads with no limit. A stuck backend call must not block gateway stop.
        for t in (self._prefetch_thread, self._sync_thread):
            if t and t.is_alive():
                t.join(timeout=5.0)
        self._shutdown_backend()

    def initialize(self, session_id: str, **kwargs) -> None:
        hermes_home = kwargs.get("hermes_home")
        if not hermes_home:
            from hermes_constants import get_hermes_home
            hermes_home = str(get_hermes_home())
        self._config = cfg = _load_config(hermes_home)
        self._mode, self._api_key, self._host = "oss", "", ""
        self._infer = cfg.get("infer") is True
        profile = str(kwargs.get("agent_identity") or _DEFAULT_PROFILE)
        self._agent_id = profile if _ID_RE.fullmatch(profile) else None
        self._platform = kwargs.get("platform")
        self._channel = self._platform or "cli"
        self._chat_id = kwargs.get("chat_id")
        allowed = cfg.get("allowed_users")
        self._allowed = (None if "allowed_users" not in cfg else
                         {p for p in allowed if _is_principal(p)} if isinstance(allowed, list) else set())
        self._aliases = {k: v for k, v in (cfg.get("user_aliases") or {}).items() if _is_principal(k) and _is_principal(v)}
        self._nudge_every = max(0, int(cfg.get("save_nudge_every", 5)))
        with self._prefetch_lock:
            self._user_id = self._sender(kwargs.get("user_id"))
            self._prefetch_query, self._prefetch_result, self._prefetch_done = None, "", False
        self._writes = kwargs.get("agent_context", "primary") == "primary"
        self._sync_max_chars = int(cfg.get("sync_max_chars") or self._sync_max_chars)
        if cfg.get("mode") != "oss":
            self._backend, self._init_error = None, "scoped_mem0 supports mode 'oss' only"
            return
        self._backend = self._create_backend()
        memory = getattr(self._backend, "_memory", None)
        if memory is not None:
            memory.custom_instructions = cfg.get("extraction_instructions") or EXTRACTION_INSTRUCTIONS
        logger.info("scoped_mem0 init: profile=%s platform=%s user=%s context=%s backend=%s", self._agent_id, self._platform,
                    "verified" if self._user_id else "none", kwargs.get("agent_context", "primary"), "ok" if self._backend else "none")

    # -- scoping ---------------------------------------------------------------------------

    def _sender(self, raw_id) -> Optional[str]:
        """Principal for a gateway sender id; None if invalid or not on ``allowed_users`` (when set)."""
        p = principal(self._platform, raw_id)
        if not p or (self._allowed is not None and p not in self._allowed):
            return None
        return self._aliases.get(p, p)

    @staticmethod
    def _owned(row: Optional[dict], user: Optional[str], agent: Optional[str]) -> bool:
        return bool(isinstance(row, dict) and user and agent
                    and row.get("user_id") == user and row.get("agent_id") == agent)

    def _search(self, query: str, top_k: int = 10, rerank: bool = False, backend=None) -> list:
        return self._scoped_search(query, self._user_id, self._agent_id, backend or self._backend, top_k)

    def _scoped_search(self, query, user, agent, backend, top_k):
        if not user or not agent or backend is None:
            return []
        rows = []
        for owner in (user, profile_principal(agent)):
            filters = {"user_id": owner, "agent_id": agent}
            rows.extend(row for row in backend.search(query, filters=filters, top_k=top_k)
                        if self._owned(row, owner, agent))
        return sorted(rows, key=lambda row: -float(row.get("score") or 0))[:top_k]

    def _metadata(self) -> dict:
        return {k: v for k, v in (("channel", self._channel), ("chat_id", self._chat_id)) if v}

    def _add(self, messages: list, infer: bool, user: Optional[str] = None):
        user = user or self._user_id
        if not user or not self._agent_id:
            raise PermissionError("no verified user or profile for this turn")
        return self._backend.add(messages, user_id=user, agent_id=self._agent_id, infer=infer, metadata=self._metadata())

    def _get_row(self, memory_id: str) -> Optional[dict]:
        getter = getattr(getattr(self._backend, "_memory", None), "get", None)
        return getter(memory_id) if getter else None

    def _require_own(self, memory_id: str) -> None:
        if not self._owned(self._get_row(memory_id), self._user_id, self._agent_id):
            raise LookupError(f"memory not found: {memory_id}")  # same answer as a missing id: no probing

    # -- lifecycle -------------------------------------------------------------------------

    def system_prompt_block(self) -> str:
        if not self._user_id or not self._agent_id:
            return "# Memory\nNo verified user for this session: persistent memory is off."
        return f"# Memory\nActive (per user, per profile). Profile: {self._agent_id}.\n{_PROMPT_BODY}"

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        with self._prefetch_lock:
            if kwargs.get("author_is_bot"):
                self._user_id = None
            elif "author_id" in kwargs:
                self._user_id = self._sender(kwargs["author_id"])
            # A result from an earlier turn cannot become the new turn's result.
            self._prefetch_query, self._prefetch_result, self._prefetch_done = None, "", False
        self._nudge_due = bool(self._nudge_every) and (int(turn_number) - 1) % self._nudge_every == 0
        self._start_prefetch(message)

    def _start_prefetch(self, query: str) -> None:
        if not query or self._is_breaker_open():
            return
        with self._prefetch_lock:
            user, agent, backend = self._user_id, self._agent_id, self._backend
            if not user or not agent or backend is None:
                return
            key = (user, agent, query)
            if self._prefetch_query == key:
                return
            self._prefetch_query, self._prefetch_result, self._prefetch_done = key, "", False

            def _run():
                results = self._try(lambda: self._scoped_search(query, user, agent, backend, 10),
                                    logger.debug, "Scoped memory prefetch failed: %s")
                lines = [row["memory"] for row in (results or []) if row.get("memory")]
                with self._prefetch_lock:
                    if self._prefetch_query is key:
                        self._prefetch_result = "## Mem0 Memory\n" + "\n".join(f"- {line}" for line in lines) if lines else ""
                        self._prefetch_done = True

            self._prefetch_thread = spawn_context_thread(_run, name="scoped-mem0-prefetch")
            self._prefetch_thread.start()

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self._start_prefetch(query)
        with self._prefetch_lock:
            key = self._prefetch_query
            if key != (self._user_id, self._agent_id, query):
                return ""
            thread = self._prefetch_thread
        if thread:
            thread.join(timeout=3.0)
        with self._prefetch_lock:
            if self._prefetch_query is not key:
                return ""
            body = self._prefetch_result
            if self._user_id and self._agent_id and self._writes and self._nudge_due:
                body = f"{body}\n\n{_SAVE_NUDGE}".strip()
            return body

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "",
                  messages: Optional[List[Dict[str, Any]]] = None, turn_author: Optional[Dict[str, Any]] = None) -> None:
        # infer off = only explicit mem0_add facts. A raw turn (CV text, thread context) is never stored.
        if not self._infer or not self._writes or self._backend is None or self._is_breaker_open():
            return
        if turn_author is not None:
            if turn_author.get("is_bot"):
                return
            user = self._sender(turn_author.get("id"))
        else:
            user = self._user_id
        if not user or not self._agent_id:
            return
        turn = [{"role": "user", "content": _truncate_for_sync(user_content, self._sync_max_chars)},
                {"role": "assistant", "content": _truncate_for_sync(assistant_content, self._sync_max_chars)}]

        def _sync():
            self._try(lambda: self._add(turn, infer=self._infer, user=user), logger.warning, "scoped_mem0 sync failed: %s")

        with self._sync_lock:
            prev = self._sync_thread
            if prev and prev.is_alive():
                prev.join(timeout=5.0)
                if prev.is_alive():
                    return
            self._sync_thread = spawn_context_thread(_sync, name="scoped-mem0-sync")
            self._sync_thread.start()

    # -- tools -----------------------------------------------------------------------------

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return list(TOOL_SCHEMAS)

    def _tool_update(self, args: dict) -> str:
        self._require_own(args["memory_id"])
        return json.dumps(self._backend.update(args["memory_id"], args["text"]))

    def _tool_delete(self, args: dict) -> str:
        self._require_own(args["memory_id"])
        return json.dumps(self._backend.delete(args["memory_id"]))

    def _tool_forget_me(self, args: dict) -> str:
        if str(args.get("confirm", "")).lower() != "yes":
            raise PermissionError("confirm must be \"yes\"")
        self._backend._memory.delete_all(user_id=self._user_id)
        return json.dumps({"result": "All memories about you were deleted."})

    _TOOL_HANDLERS = {
        **Mem0MemoryProvider._TOOL_HANDLERS,
        "mem0_update": (("memory_id", "text"), "Update failed", _tool_update, "not_found"),
        "mem0_delete": (("memory_id",), "Delete failed", _tool_delete, "not_found"),
        "mem0_forget_me": ((), "Forget failed", _tool_forget_me, "skip"),
    }

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if not self._user_id or not self._agent_id:
            return json.dumps({"error": "Persistent memory is off: no verified user for this turn."})
        if not self._writes and tool_name in {"mem0_add", "mem0_update", "mem0_delete", "mem0_forget_me"}:
            return json.dumps({"error": "Memory changes require a primary session."})
        return super().handle_tool_call(tool_name, args, **kwargs)


def register(ctx) -> None:
    """Register scoped_mem0 as a memory provider plugin."""
    ctx.register_memory_provider(ScopedMem0Provider())
