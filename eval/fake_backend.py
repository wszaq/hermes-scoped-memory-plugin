"""In-memory stand-in for the mem0 OSS backend (plugins.memory.mem0._backend.OSSBackend).

Search is an exact AND over every filter key, ranked by word overlap. It returns the same
record shape as mem0 OSS (id, memory, score, user_id, agent_id, metadata). ``_memory`` gives
the plugin the get/delete_all calls that it reads from ``mem0.Memory``.
"""

from __future__ import annotations

import re
import uuid


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class _Memory:
    def __init__(self, rows: dict):
        self._rows = rows

    def get(self, memory_id: str):
        row = self._rows.get(memory_id)
        return dict(row) if row else None

    def delete_all(self, user_id=None, agent_id=None, run_id=None):
        doomed = [k for k, r in self._rows.items()
                  if (user_id is None or r["user_id"] == user_id) and (agent_id is None or r["agent_id"] == agent_id)]
        for k in doomed:
            del self._rows[k]
        return {"message": f"{len(doomed)} memories deleted"}


class FakeBackend:
    def __init__(self):
        self.rows: dict[str, dict] = {}
        self._memory = _Memory(self.rows)

    def search(self, query, *, filters, top_k=10, rerank=False):
        q = _words(query)
        hits = []
        for r in self.rows.values():
            if all(r.get(k) == v for k, v in filters.items()):
                score = len(q & _words(r["memory"])) / (len(q) or 1)
                if score > 0:
                    hits.append({**r, "score": score})
        return sorted(hits, key=lambda r: -r["score"])[:top_k]

    def add(self, messages, *, user_id, agent_id, infer=False, metadata=None):
        text = " ".join(m["content"] for m in messages if m.get("role") == "user")
        mid = str(uuid.uuid4())
        self.rows[mid] = {"id": mid, "memory": text, "user_id": user_id, "agent_id": agent_id, "metadata": metadata or {}}
        return {"results": [{"id": mid, "memory": text, "event": "ADD"}]}

    def update(self, memory_id, text):
        self.rows[memory_id]["memory"] = text
        return {"result": "Memory updated.", "memory_id": memory_id}

    def delete(self, memory_id):
        del self.rows[memory_id]
        return {"result": "Memory deleted.", "memory_id": memory_id}

    def close(self):
        pass
