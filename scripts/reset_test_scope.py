"""Wipe the dummy `test` scope so fixtures don't carry stale schema.

Throwaway dev helper. Safe: only touches the `test` collection.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chromadb

from src.config import load_config

cfg = load_config()
client = chromadb.PersistentClient(path=cfg.memory_dir)
existing = [c.name for c in client.list_collections()]
if "test" in existing:
    client.delete_collection("test")
    print("deleted 'test' scope")
else:
    print("'test' scope did not exist — nothing to delete")
print("remaining scopes:", [c.name for c in client.list_collections()])
