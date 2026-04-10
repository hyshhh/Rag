#!/usr/bin/env python3
"""
demo.py — Quick demo showing the full pipeline without needing model endpoints.
Demonstrates the architecture with simulated outputs.
"""

import json
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.ship_database import ShipDatabase


def demo_database():
    """Demo: database operations with simulated embeddings."""
    print("=" * 60)
    print("🚢 Ship RAG System — Demo Mode")
    print("=" * 60)

    db = ShipDatabase(db_path="demo_ships.json")

    # Simulate embeddings (random for demo; real ones come from Qwen3-Embedding)
    np.random.seed(42)
    dim = 1024

    demo_ships = [
        ("CN-001", "白色船体、蓝色甲板", "大型集装箱货轮，长约300米，船头有中国远洋标志"),
        ("CN-002", "灰色涂装", "海军驱逐舰，约150米长，配备舰炮和导弹发射装置"),
        ("JP-007", "黑色船体、黄色烟囱", "日本籍油轮，船体修长，甲板中央有大型管道"),
        ("KR-015", "白色船体、红色条纹", "韩国客轮，三层甲板，舷侧有大量舷窗"),
        ("US-042", "深灰色涂装", "美国籍散货船，约200米长，船头有大型吊车"),
    ]

    print("\n📦 Adding ships to database...")
    for sid, color, desc in demo_ships:
        emb = np.random.randn(dim).astype(np.float32)
        db.add_ship(sid, color, desc, emb)
    print(f"  Total ships: {len(db.ships)}")

    # Exact match
    print("\n🔍 Exact match test: CN-001")
    result = db.get_ship("CN-001")
    if result:
        print(f"  Found: {result['color']} — {result['description'][:50]}")

    # Similarity search
    print("\n🔍 Similarity search (random query vector):")
    query = np.random.randn(dim).astype(np.float32)
    similar = db.find_similar(query, top_k=3)
    for i, (sid, sim, info) in enumerate(similar, 1):
        print(f"  #{i}: {sid} (sim={sim:.4f}) — {info['color']}")

    # Non-existent side number → similarity fallback
    print("\n🔍 Non-existent side number 'XX-999' → similarity fallback:")
    exact = db.get_ship("XX-999")
    if not exact:
        print("  No exact match, falling back to similarity search...")
        similar = db.find_similar(query, top_k=3)
        for i, (sid, sim, info) in enumerate(similar, 1):
            print(f"  #{i}: {sid} (sim={sim:.4f}) — {info['color']}")

    print("\n✅ Demo complete. Check demo_ships.json for saved database.")


if __name__ == "__main__":
    demo_database()
