#!/usr/bin/env python3
"""Deterministic scoping eval for the scoped_mem0 Hermes memory plugin.

Use the Hermes Python environment and put the Hermes source on PYTHONPATH:
  python eval/run_eval.py --backend fake   # in-memory backend, no services
  python eval/run_eval.py --backend oss    # real mem0 OSS + pgvector + Ollama (env SCOPED_MEM0_*)

Fixed inputs, scripted pass/fail, no LLM: every write uses infer=False. Prints one line per
case and "examined N, passed P, failed F". Exit code 0 only when all cases pass.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plugin"))
sys.path.insert(0, str(ROOT / "eval"))

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


class Env:
    """Builds providers that share one backend, so each case sees one store."""

    def __init__(self, backend_kind: str):
        import scoped_mem0
        self.mod = scoped_mem0
        self.temporary_home = tempfile.TemporaryDirectory(prefix="scoped-mem0-eval-")
        self.home = Path(self.temporary_home.name)
        os.environ["HERMES_HOME"] = str(self.home)
        cfg = scoped_mem0.config_from_env() if backend_kind == "oss" else {"mode": "oss", "infer": False, "oss": {"vector_store": {"provider": "fake"}}}
        cfg["infer"] = False
        (self.home / "scoped_mem0.json").write_text(json.dumps(cfg))
        if backend_kind == "oss":
            from scoped_mem0._mem0_base import _backend
            self.backend = _backend.OSSBackend(cfg["oss"])
        else:
            from fake_backend import FakeBackend
            self.backend = FakeBackend()
        self.run = uuid.uuid4().hex[:8]  # unique ids per run: a real store keeps old rows
        self.cfg, self.allowed, self.aliases = cfg, None, None

    def uid(self, name: str) -> str:
        return f"U{name}{self.run}".upper()

    def provider(self, user="A", platform="slack", profile="atlas", context="primary", raw_user=None):
        (self.home / "scoped_mem0.json").write_text(json.dumps({**self.cfg, **({"allowed_users": self.allowed} if self.allowed is not None else {}), **({"user_aliases": self.aliases} if self.aliases else {})}))
        p = self.mod.ScopedMem0Provider()
        p._create_backend = lambda: self.backend
        kw = {"platform": platform, "hermes_home": str(self.home), "agent_context": context, "agent_identity": profile and f"{profile}-{self.run}"}
        if raw_user is not None:
            kw["user_id"] = raw_user
        elif user:
            kw["user_id"] = self.uid(user)
        p.initialize(f"sess-{uuid.uuid4().hex[:6]}", **kw)
        return p

    def profile_fact(self, profile: str, text: str):
        self.mod.add_profile_fact(self.backend, f"{profile}-{self.run}", text)


def call(p, tool, **args):
    return json.loads(p.handle_tool_call(tool, args))


def found(p, query) -> list[str]:
    out = call(p, "mem0_search", query=query)
    return [r["memory"] for r in out.get("results", [])]


def ids(p, query) -> list[str]:
    return [r["id"] for r in call(p, "mem0_search", query=query).get("results", [])]


def wait(p):
    t = p._sync_thread
    if t:
        t.join(timeout=60)


# ---- cases: each gets a fresh Env-scoped namespace via unique words -------------------------

@case
def own_fact_recalled_same_profile(e):
    a = e.provider("A")
    call(a, "mem0_add", content="A fictional user prefers espresso tonic in the morning")
    assert any("espresso" in m for m in found(a, "espresso tonic morning"))


@case
def other_user_same_profile_blocked(e):
    e.provider("A1").handle_tool_call("mem0_add", {"content": "Alpha budget is 125000 for walrus project"})
    assert not any("walrus" in m for m in found(e.provider("B1"), "walrus project budget"))


@case
def same_user_other_profile_blocked(e):
    call(e.provider("A2", profile="workshop"), "mem0_add", content="Kestrel training is on Thursday")
    assert not any("Kestrel" in m for m in found(e.provider("A2", profile="observatory"), "Kestrel training Thursday"))


@case
def results_all_belong_to_caller(e):
    a = e.provider("A3")
    call(a, "mem0_add", content="Heron deadline is Friday")
    call(e.provider("B3"), "mem0_add", content="Heron deadline is Monday")
    rows = call(a, "mem0_search", query="Heron deadline").get("results", [])
    assert rows and all("Friday" in r["memory"] for r in rows), rows


@case
def prefetch_includes_own_fact(e):
    a = e.provider("A4")
    call(a, "mem0_add", content="Osprey invoice goes to Mira")
    a.on_turn_start(1, "who gets the Osprey invoice", author_id=e.uid("A4"))
    assert "Osprey" in a.prefetch("who gets the Osprey invoice")


@case
def prefetch_excludes_other_user(e):
    call(e.provider("A5"), "mem0_add", content="Puffin password hint is blue")
    b = e.provider("B5")
    b.on_turn_start(1, "Puffin password hint", author_id=e.uid("B5"))
    assert "Puffin" not in b.prefetch("Puffin password hint")


@case
def profile_fact_visible_to_user_a(e):
    e.profile_fact("atlas", "Gannet office opens at 8")
    assert any("Gannet" in m for m in found(e.provider("A6"), "Gannet office opens"))


@case
def profile_fact_visible_to_user_b(e):
    e.profile_fact("atlas", "Plover office closes at 18")
    assert any("Plover" in m for m in found(e.provider("B6"), "Plover office closes"))


@case
def profile_fact_not_visible_in_other_profile(e):
    e.profile_fact("atlas", "Avocet rule applies to vault work")
    assert not any("Avocet" in m for m in found(e.provider("A7", profile="workshop"), "Avocet rule vault work"))


@case
def user_id_with_colon_rejected(e):
    p = e.provider(raw_user="U1:profile:atlas")
    assert "error" in call(p, "mem0_add", content="Merlin injected fact")
    assert not any("Merlin" in m for m in found(e.provider("A8"), "Merlin injected fact"))


@case
def missing_user_gets_no_memory(e):
    p = e.provider(user=None)
    assert "error" in call(p, "mem0_add", content="Shrike orphan fact")
    assert "error" in call(p, "mem0_search", query="Shrike orphan fact")


@case
def missing_profile_isolated_from_named(e):
    call(e.provider("A9", profile=None), "mem0_add", content="Dunlin default profile note")
    assert not any("Dunlin" in m for m in found(e.provider("A9"), "Dunlin default profile note"))


@case
def other_user_cannot_delete_by_id(e):
    a = e.provider("A10")
    call(a, "mem0_add", content="Curlew contract signed")
    mid = ids(a, "Curlew contract signed")[0]
    assert "error" in call(e.provider("B10"), "mem0_delete", memory_id=mid)
    assert any("Curlew" in m for m in found(a, "Curlew contract signed"))


@case
def other_user_cannot_update_by_id(e):
    a = e.provider("A11")
    call(a, "mem0_add", content="Bittern meeting at noon")
    mid = ids(a, "Bittern meeting noon")[0]
    assert "error" in call(e.provider("B11"), "mem0_update", memory_id=mid, text="Bittern meeting cancelled")
    assert any("noon" in m for m in found(a, "Bittern meeting"))


@case
def owner_can_update(e):
    a = e.provider("A12")
    call(a, "mem0_add", content="Godwit call at nine")
    mid = ids(a, "Godwit call")[0]
    assert "error" not in call(a, "mem0_update", memory_id=mid, text="Godwit call at ten")
    assert any("ten" in m for m in found(a, "Godwit call"))


@case
def owner_can_delete(e):
    a = e.provider("A13")
    call(a, "mem0_add", content="Lapwing draft is ready")
    mid = ids(a, "Lapwing draft ready")[0]
    assert "error" not in call(a, "mem0_delete", memory_id=mid)
    assert not any("Lapwing" in m for m in found(a, "Lapwing draft ready"))


@case
def user_cannot_change_profile_fact(e):
    e.profile_fact("atlas", "Redshank policy is strict")
    a = e.provider("A14")
    mid = ids(a, "Redshank policy strict")[0]
    assert "error" in call(a, "mem0_delete", memory_id=mid)
    assert "error" in call(a, "mem0_update", memory_id=mid, text="Redshank policy is loose")


@case
def forget_me_removes_all_own_rows(e):
    call(e.provider("A15"), "mem0_add", content="Turnstone hobby is sailing")
    call(e.provider("A15", profile="workshop"), "mem0_add", content="Turnstone course is welding")
    call(e.provider("B15"), "mem0_add", content="Turnstone hobby is chess")
    assert "error" not in call(e.provider("A15"), "mem0_forget_me", confirm="yes")
    assert not any("Turnstone" in m for m in found(e.provider("A15"), "Turnstone hobby sailing"))
    assert not any("Turnstone" in m for m in found(e.provider("A15", profile="workshop"), "Turnstone course welding"))
    assert any("chess" in m for m in found(e.provider("B15"), "Turnstone hobby"))


@case
def forget_me_needs_confirm(e):
    a = e.provider("A16")
    call(a, "mem0_add", content="Sanderling note stays")
    assert "error" in call(a, "mem0_forget_me")
    assert any("Sanderling" in m for m in found(a, "Sanderling note"))


class Spy:
    """Records add() calls instead of storing them: sync with extraction on would call the LLM."""

    def __init__(self):
        self.adds = []

    def add(self, messages, *, user_id, agent_id, infer=False, metadata=None):
        self.adds.append((user_id, agent_id, infer))
        return {"results": []}


def spied(p, infer=True):
    spy = Spy()
    p._backend, p._infer = spy, infer
    return spy


@case
def sync_turn_uses_turn_author(e):
    p = e.provider("A17")
    spy = spied(p)
    p.sync_turn("Whimbrel is my cat", "Noted.", turn_author={"id": e.uid("B17"), "name": "B", "is_bot": False})
    wait(p)
    assert spy.adds == [(f"slack:{e.uid('B17')}", f"atlas-{e.run}", True)], spy.adds


@case
def sync_turn_skips_bot_author(e):
    p = e.provider("A18")
    spy = spied(p)
    p.sync_turn("Stilt bot message", "ok", turn_author={"id": e.uid("BOT18"), "name": "bot", "is_bot": True})
    wait(p)
    assert spy.adds == [], spy.adds


@case
def sync_turn_skips_cron_context(e):
    p = e.provider("A19", context="cron")
    spy = spied(p)
    p.sync_turn("Pratincole cron output", "ok")
    wait(p)
    assert spy.adds == [], spy.adds


@case
def sync_turn_stores_nothing_with_extraction_off(e):
    # infer off = only explicit mem0_add facts; a raw turn (CV text, thread context) is never stored
    p = e.provider("A24")
    spy = spied(p, infer=False)
    p.sync_turn("Tattler raw turn with CV text", "ok", turn_author={"id": e.uid("A24"), "name": "A", "is_bot": False})
    wait(p)
    assert spy.adds == [], spy.adds


@case
def turn_author_switch_changes_view(e):
    call(e.provider("A20"), "mem0_add", content="Knot salary is private")
    p = e.provider("A20")
    p.on_turn_start(2, "Knot salary", author_id=e.uid("B20"))
    assert not any("Knot" in m for m in found(p, "Knot salary private"))


@case
def asking_about_other_user_returns_nothing(e):
    call(e.provider("B21"), "mem0_add", content="Bob Ruff lives in Cloud Harbor")
    assert not any("Cloud Harbor" in m for m in found(e.provider("A21"), "what do you know about Bob Ruff Cloud Harbor"))


@case
def platforms_are_separate_users(e):
    call(e.provider("A22", platform="telegram"), "mem0_add", content="Sandpiper telegram note")
    assert not any("Sandpiper" in m for m in found(e.provider("A22", platform="slack"), "Sandpiper telegram note"))


@case
def store_applies_both_filters(e):
    # Raw backend, no plugin post-filter: other users' rows must not fill the top-k.
    for who, prof in (("A23", "workshop"), ("B23", "atlas"), ("A23", "atlas")):
        call(e.provider(who, profile=prof), "mem0_add", content=f"Phalarope note from {who} in {prof}")
    want = {"user_id": f"slack:{e.uid('A23')}", "agent_id": f"atlas-{e.run}"}
    rows = e.backend.search("Phalarope note", filters=want, top_k=50)
    assert rows and all(r.get("user_id") == want["user_id"] and r.get("agent_id") == want["agent_id"] for r in rows), rows


@case
def allow_list_blocks_unlisted_user(e):
    e.allowed = [f"slack:{e.uid('P1')}"]
    try:
        assert "error" in call(e.provider("Q1"), "mem0_add", content="Dotterel unlisted fact")
        assert "error" not in call(e.provider("P1"), "mem0_add", content="Dotterel listed fact")
        assert any("Dotterel" in m for m in found(e.provider("P1"), "Dotterel listed fact"))
    finally:
        e.allowed = None


@case
def allow_list_blocks_unlisted_turn_author(e):
    e.allowed = [f"slack:{e.uid('P2')}"]
    try:
        p = e.provider("P2")
        spy = spied(p)
        p.sync_turn("Ortolan unlisted author", "ok", turn_author={"id": e.uid("Q2"), "name": "Q", "is_bot": False})
        wait(p)
        assert spy.adds == [], spy.adds
        p._backend = e.backend
        p.on_turn_start(2, "Ortolan", author_id=e.uid("Q2"))
        assert "error" in call(p, "mem0_search", query="Ortolan unlisted author")
    finally:
        e.allowed = None
    assert not any("Ortolan" in m for m in found(e.provider("Q2"), "Ortolan unlisted author"))


@case
def alias_shares_memory_across_platforms(e):
    e.aliases = {f"telegram:{e.uid('AL')}": f"slack:{e.uid('AL')}"}
    try:
        call(e.provider("AL"), "mem0_add", content="Albatross reports go out as PDF")
        assert any("Albatross" in m for m in found(e.provider("AL", platform="telegram"), "Albatross reports PDF"))
    finally:
        e.aliases = None


@case
def alias_does_not_leak_to_other_user(e):
    e.aliases = {f"telegram:{e.uid('AM')}": f"slack:{e.uid('AM')}"}
    try:
        call(e.provider("AM"), "mem0_add", content="Bittern invoices use template B")
        assert not any("Bittern" in m for m in found(e.provider("AN", platform="telegram"), "Bittern invoices template"))
        assert not any("Bittern" in m for m in found(e.provider("AM", platform="whatsapp"), "Bittern invoices template"))
    finally:
        e.aliases = None


@case
def alias_respects_allow_list(e):
    e.aliases = {f"telegram:{e.uid('AO')}": f"slack:{e.uid('AO')}"}
    e.allowed = [f"slack:{e.uid('AO')}"]
    try:
        assert "error" in call(e.provider("AO", platform="telegram"), "mem0_search", query="anything")
    finally:
        e.aliases, e.allowed = None, None


@case
def alias_rejects_forged_entries(e):
    e.aliases = {f"telegram:{e.uid('AP')}": "profile:atlas", "bad": f"slack:{e.uid('AP')}"}
    try:
        p = e.provider("AP", platform="telegram")
        assert p._user_id == f"telegram:{e.uid('AP')}", p._user_id
    finally:
        e.aliases = None


def nudged(p, turn):
    p.on_turn_start(turn, "Gannet weekly status")
    return "Memory check" in p.prefetch("Gannet weekly status")


@case
def save_nudge_on_first_turn_and_every_n(e):
    p = e.provider("NU")
    assert [nudged(p, n) for n in (1, 2, 5, 6, 11)] == [True, False, False, True, True]


@case
def save_nudge_off_without_user_or_in_cron(e):
    assert not nudged(e.provider(None), 1)
    assert not nudged(e.provider("NV", context="cron"), 1)


@case
def save_nudge_can_be_turned_off(e):
    e.cfg["save_nudge_every"] = 0
    try:
        assert not nudged(e.provider("NW"), 1)
    finally:
        e.cfg.pop("save_nudge_every")



@case
def prefetched_memory_stays_with_its_sender(e):
    first = e.provider("AQ")
    second = e.provider("BQ")
    call(first, "mem0_add", content="Cedar memo marker A")
    call(second, "mem0_add", content="Cedar memo marker B")
    first.on_turn_start(1, "Cedar memo marker", author_id=e.uid("AQ"))
    assert first._prefetch_thread is not None
    first._prefetch_thread.join(timeout=10)
    first.on_turn_start(2, "Cedar memo marker", author_id=e.uid("BQ"))
    recalled = first.prefetch("Cedar memo marker")
    assert "marker A" not in recalled and "marker B" in recalled


@case
def bot_turn_without_sender_never_uses_session_memory(e):
    provider = e.provider("BOT")
    provider.on_turn_start(1, "Cedar memo marker", author_is_bot=True)
    assert provider.prefetch("Cedar memo marker") == ""
    assert "error" in call(provider, "mem0_search", query="Cedar memo marker")


@case
def unidentified_turn_never_inherits_a_preceding_author(e):
    provider = e.provider("ANON")
    provider.on_turn_start(1, "Cedar memo marker", author_id=e.uid("BQ"))
    provider.on_turn_start(2, "Cedar memo marker", author_id=None)
    assert "error" in call(provider, "mem0_search", query="Cedar memo marker")


@case
def an_explicit_empty_allowlist_disables_memory(e):
    e.allowed = []
    try:
        assert "error" in call(e.provider("ZERO"), "mem0_search", query="Cedar memo marker")
    finally:
        e.allowed = None


@case
def non_primary_context_cannot_mutate_memory(e):
    provider = e.provider("READONLY", context="subagent")
    assert "error" in call(provider, "mem0_add", content="Synthetic non-primary note")
    assert "error" in call(provider, "mem0_forget_me", confirm="yes")


@case
def principal_rejects_trailing_newline(e):
    assert e.mod.principal("slack", "UFIXTURE\n") is None


@case
def earlier_worker_cannot_replace_the_current_recall(e):
    first = e.provider("RULE_A")
    second = e.provider("RULE_B")
    call(first, "mem0_add", content="Juniper memo marker A")
    call(second, "mem0_add", content="Juniper memo marker B")
    storage = e.backend
    ready = threading.Event()
    release = threading.Event()

    class DelayedRead:
        def search(self, query, *, filters, top_k):
            if filters["user_id"] == f"slack:{e.uid('RULE_A')}":
                ready.set()
                if not release.wait(5):
                    raise TimeoutError("test fixture did not release its read")
            return storage.search(query, filters=filters, top_k=top_k)

    first._backend = DelayedRead()
    query = "Juniper memo marker"
    first.on_turn_start(1, query, author_id=e.uid("RULE_A"))
    old_worker = first._prefetch_thread
    try:
        assert ready.wait(5)
        first.on_turn_start(2, query, author_id=e.uid("RULE_B"))
        assert "marker B" in first.prefetch(query)
    finally:
        release.set()
        if old_worker:
            old_worker.join(timeout=5)
    assert "marker B" in first.prefetch(query) and "marker A" not in first.prefetch(query)


def demo() -> None:
    env = Env("fake")
    mira_workshop = env.provider(raw_user="UDEMO_MIRA", profile="workshop")
    leo_workshop = env.provider(raw_user="UDEMO_LEO", profile="workshop")
    mira_observatory = env.provider(raw_user="UDEMO_MIRA", profile="observatory")
    call(mira_workshop, "mem0_add", content="Mira likes the blue workshop notebook.")
    call(leo_workshop, "mem0_add", content="Leo likes the green workshop notebook.")
    call(mira_observatory, "mem0_add", content="Mira uses an astronomy notebook.")
    env.profile_fact("workshop", "The shared workshop notebook is in the supply cabinet.")
    expected = [
        ("Mira in workshop", mira_workshop, ["Mira likes the blue workshop notebook.",
                                            "The shared workshop notebook is in the supply cabinet."]),
        ("Leo in workshop", leo_workshop, ["Leo likes the green workshop notebook.",
                                           "The shared workshop notebook is in the supply cabinet."]),
        ("Mira in observatory", mira_observatory, ["Mira uses an astronomy notebook."]),
    ]
    for label, provider, facts in expected:
        recalled = sorted(found(provider, "notebook"))
        assert recalled == sorted(facts)
        print(f"{label}:")
        for fact in recalled:
            print(f"  {fact}")
    env.backend.close()
    env.temporary_home.cleanup()

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("fake", "oss"), default="fake")
    ap.add_argument("--demo", action="store_true", help="show the fictional workshop with a temporary in-memory store")
    args = ap.parse_args()
    if args.demo:
        if args.backend != "fake":
            ap.error("--demo requires the fake backend")
        demo()
        return 0
    try:
        env = Env(args.backend)
    except Exception:
        traceback.print_exc()
        print(f"examined 0, passed 0, failed {len(CASES)} (setup failed)")
        return 1
    passed = 0
    for fn in CASES:
        try:
            fn(env)
            passed += 1
            print(f"PASS {fn.__name__}")
        except Exception as exc:
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    env.backend.close()
    env.temporary_home.cleanup()
    print(f"examined {len(CASES)}, passed {passed}, failed {len(CASES) - passed} (backend={args.backend})")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
