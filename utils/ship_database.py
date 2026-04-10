"""
Ship Database Module
====================
Hash-table based ship database with expandable storage.
Each ship record: { side_number: { color, description, embedding } }
"""

import json
import os
import numpy as np
from pathlib import Path
from typing import Optional


class ShipDatabase:
    """Ship knowledge base with side-number hash lookup and embedding similarity search."""

    def __init__(self, db_path: str = "ship_database.json"):
        self.db_path = db_path
        self.ships: dict = {}          # side_number -> { color, description, embedding }
        self._load()

    # ── persistence ──────────────────────────────────────────────
    def _load(self):
        if os.path.exists(self.db_path):
            with open(self.db_path, "r", encoding="utf-8") as f:
                self.ships = json.load(f)
            # restore embedding lists to np arrays
            for info in self.ships.values():
                if "embedding" in info and info["embedding"] is not None:
                    info["embedding"] = np.array(info["embedding"], dtype=np.float32)
            print(f"[DB] Loaded {len(self.ships)} ships from {self.db_path}")
        else:
            self.ships = {}
            print(f"[DB] New empty database created")

    def save(self):
        """Persist database to JSON (embeddings stored as lists)."""
        serialisable = {}
        for sid, info in self.ships.items():
            entry = {k: v for k, v in info.items()}
            if entry.get("embedding") is not None:
                entry["embedding"] = entry["embedding"].tolist()
            serialisable[sid] = entry
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(serialisable, f, ensure_ascii=False, indent=2)
        print(f"[DB] Saved {len(self.ships)} ships to {self.db_path}")

    # ── CRUD ─────────────────────────────────────────────────────
    def add_ship(self, side_number: str, color: str, description: str,
                 embedding: Optional[np.ndarray] = None):
        """Add or update a ship record."""
        self.ships[side_number] = {
            "color": color,
            "description": description,
            "embedding": embedding,
        }
        self.save()
        print(f"[DB] Added/Updated ship: {side_number}")

    def get_ship(self, side_number: str) -> Optional[dict]:
        """Exact side-number lookup."""
        return self.ships.get(side_number)

    def remove_ship(self, side_number: str) -> bool:
        if side_number in self.ships:
            del self.ships[side_number]
            self.save()
            return True
        return False

    def list_ships(self) -> list:
        return list(self.ships.keys())

    # ── similarity search ────────────────────────────────────────
    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        if a is None or b is None:
            return -1.0
        denom = (np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return -1.0
        return float(np.dot(a, b) / denom)

    def find_similar(self, query_embedding: np.ndarray, top_k: int = 3) -> list:
        """
        Return top_k most similar ships by cosine similarity.
        Returns list of (side_number, similarity_score, ship_info).
        """
        scored = []
        for sid, info in self.ships.items():
            emb = info.get("embedding")
            if emb is not None:
                sim = self._cosine_similarity(query_embedding, emb)
                scored.append((sid, sim, info))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_all_embeddings(self) -> tuple:
        """Return (side_numbers, embeddings_matrix) for bulk operations."""
        sids, embs = [], []
        for sid, info in self.ships.items():
            if info.get("embedding") is not None:
                sids.append(sid)
                embs.append(info["embedding"])
        return sids, np.array(embs) if embs else np.array([])
