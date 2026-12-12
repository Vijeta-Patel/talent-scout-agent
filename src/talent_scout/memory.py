"""Long-term memory: user preferences remembered across runs (stretch goal).

LangGraph separates two kinds of memory:
- the *checkpointer* (MemorySaver) saves one run's state per thread, which is
  what lets a paused run resume;
- the *Store* holds facts that outlive any one thread, keyed by namespace.

We use LangGraph's InMemoryStore and persist it to a small JSON file between
processes, so a preference such as currency survives a restart.
Namespace: ("preferences", <user_id>), key: "defaults".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

DATA_FILE = Path(".data/memory.json")
PREFS_KEY = "defaults"


def namespace(user_id: str) -> tuple[str, str]:
    return ("preferences", user_id or "default")


def load_store(path: Path = DATA_FILE) -> InMemoryStore:
    store = InMemoryStore()
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            data = {}
        for user_id, prefs in data.items():
            store.put(namespace(user_id), PREFS_KEY, prefs)
    return store


def save_store(store: BaseStore, path: Path = DATA_FILE) -> None:
    items = store.search(("preferences",), limit=1000)
    data = {item.namespace[1]: item.value for item in items}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def get_prefs(store: BaseStore | None, user_id: str) -> dict[str, Any]:
    if store is None:
        return {}
    item = store.get(namespace(user_id), PREFS_KEY)
    return dict(item.value) if item else {}


def update_prefs(store: BaseStore | None, user_id: str, **changes: Any) -> None:
    if store is None:
        return
    prefs = get_prefs(store, user_id)
    prefs.update({k: v for k, v in changes.items() if v})
    store.put(namespace(user_id), PREFS_KEY, prefs)
