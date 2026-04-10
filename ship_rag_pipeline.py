#!/usr/bin/env python3
"""
ship_rag_pipeline.py  —  End-to-End Ship Identification RAG Pipeline
======================================================================

Pipeline: Image → YOLOv8 Ship Detection → Qwen3.5-VL Recognition
          → Embedding Search (exact / similarity) → Qwen3.5-2B Report

Usage:
    python ship_rag_pipeline.py --image path/to/ship.jpg
    python ship_rag_pipeline.py --image path/to/ship.jpg --add-to-db
    python ship_rag_pipeline.py --interactive
    python ship_rag_pipeline.py --manage-db add  --side-number "CN-001" --color "白色" --description "大型集装箱货轮"
    python ship_rag_pipeline.py --manage-db list
    python ship_rag_pipeline.py --manage-db remove --side-number "CN-001"
    python ship_rag_pipeline.py --manage-db seed  # load demo data
"""

import argparse
import json
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as cfg
from utils.detector import ShipDetector
from utils.recognizer import ShipRecognizer
from utils.embedding import EmbeddingClient
from utils.ship_database import ShipDatabase
from utils.rag import RAGGenerator


def run_detection(image_path: str) -> list:
    """Step 1: Detect ships in the image."""
    print("\n" + "=" * 60)
    print("🚢 Step 1: YOLOv8 Ship Detection")
    print("=" * 60)
    detector = ShipDetector(
        model_path=cfg.YOLO_MODEL,
        confidence=cfg.YOLO_CONFIDENCE,
        device=cfg.YOLO_DEVICE,
    )
    detections = detector.detect(image_path, save_crops=True,
                                  output_dir=cfg.CROP_OUTPUT_DIR)
    if not detections:
        print("⚠️  No objects detected in the image.")
    for i, det in enumerate(detections):
        print(f"  Detection {i+1}: {det['class_name']} "
              f"(conf={det['confidence']:.2f}) bbox={det['bbox']}")
    return detections


def run_recognition(crop_path: str) -> dict:
    """Step 2: Recognise ship attributes from cropped image."""
    print("\n" + "=" * 60)
    print("🔍 Step 2: Qwen3.5-VL Ship Recognition")
    print("=" * 60)
    recognizer = ShipRecognizer(
        base_url=cfg.VLM_BASE_URL,
        api_key=cfg.VLM_API_KEY,
        model=cfg.VLM_MODEL,
    )
    info = recognizer.recognise(crop_path)
    print(f"  Side Number : {info['side_number']}")
    print(f"  Color       : {info['color']}")
    print(f"  Description : {info['description']}")
    return info


def run_embedding_search(query_info: dict, db: ShipDatabase) -> tuple:
    """Step 3: Embed query and search database."""
    print("\n" + "=" * 60)
    print("📊 Step 3: Embedding & Database Search")
    print("=" * 60)

    embedder = EmbeddingClient(
        base_url=cfg.EMBED_BASE_URL,
        api_key=cfg.EMBED_API_KEY,
        model=cfg.EMBED_MODEL,
    )

    # Generate embedding for the query ship
    query_emb = embedder.embed_ship_description(
        query_info["color"], query_info["description"]
    )
    query_info["_embedding"] = query_emb

    # Try exact match first
    exact = db.get_ship(query_info["side_number"])
    if exact:
        print(f"  ✅ Exact match found: side_number={query_info['side_number']}")
        return "exact", exact

    # Fallback: similarity search
    print(f"  ⚠️  No exact match for '{query_info['side_number']}', searching similar...")
    similar = db.find_similar(query_emb, top_k=cfg.SIMILARITY_TOP_K)
    if similar:
        for i, (sid, sim, info) in enumerate(similar, 1):
            print(f"  #{i}: {sid}  similarity={sim:.4f}")
    else:
        print("  ❌ No ships in database to compare.")
    return "similar", similar


def run_rag_report(query_info: dict, match_type: str, match_result) -> str:
    """Step 4: Generate natural-language report via Qwen3.5-2B."""
    print("\n" + "=" * 60)
    print("📝 Step 4: RAG Report Generation (Qwen3.5-2B)")
    print("=" * 60)

    rag = RAGGenerator(
        base_url=cfg.LLM_BASE_URL,
        api_key=cfg.LLM_API_KEY,
        model=cfg.LLM_MODEL,
    )
    if match_type == "exact":
        report = rag.generate(query_info, match_result)
    else:
        report = rag.generate(query_info, match_result)

    print("\n" + "─" * 60)
    print(report)
    print("─" * 60)
    return report


def pipeline(image_path: str, add_to_db: bool = False):
    """Run the full identification pipeline."""
    print(f"\n🚢 Ship RAG Pipeline — Processing: {image_path}")
    db = ShipDatabase(db_path=cfg.DB_PATH)

    # Step 1: Detect
    detections = run_detection(image_path)
    if not detections:
        print("No ships detected. Exiting.")
        return

    # Process each detected ship
    for i, det in enumerate(detections):
        crop_path = det.get("crop_path", image_path)
        if not crop_path or not os.path.exists(crop_path):
            crop_path = image_path

        # Step 2: Recognise
        query_info = run_recognition(crop_path)

        # Step 3: Search
        match_type, match_result = run_embedding_search(query_info, db)

        # Step 4: Report
        report = run_rag_report(query_info, match_type, match_result)

        # Optional: add to database
        if add_to_db and query_info.get("_embedding") is not None:
            print(f"\n  ➕ Adding {query_info['side_number']} to database...")
            embedder = EmbeddingClient(
                base_url=cfg.EMBED_BASE_URL,
                api_key=cfg.EMBED_API_KEY,
                model=cfg.EMBED_MODEL,
            )
            db.add_ship(
                side_number=query_info["side_number"],
                color=query_info["color"],
                description=query_info["description"],
                embedding=query_info["_embedding"],
            )

    print("\n✅ Pipeline complete.")


# ─── Database Management ─────────────────────────────────────────

def manage_db(action: str, side_number: str = "", color: str = "",
              description: str = ""):
    """Database management CLI."""
    db = ShipDatabase(db_path=cfg.DB_PATH)

    if action == "list":
        print(f"\n📋 Ships in database ({len(db.ships)} total):")
        for sid, info in db.ships.items():
            print(f"  • {sid}: color={info['color']}  desc={info['description'][:50]}...")

    elif action == "add":
        if not side_number:
            print("Error: --side-number is required for add")
            return
        embedder = EmbeddingClient(
            base_url=cfg.EMBED_BASE_URL, api_key=cfg.EMBED_API_KEY, model=cfg.EMBED_MODEL
        )
        emb = embedder.embed_ship_description(color, description)
        db.add_ship(side_number, color, description, emb)
        print(f"✅ Added: {side_number}")

    elif action == "remove":
        if db.remove_ship(side_number):
            print(f"✅ Removed: {side_number}")
        else:
            print(f"❌ Not found: {side_number}")

    elif action == "seed":
        seed_demo_data(db)
    else:
        print(f"Unknown action: {action}")


def seed_demo_data(db: ShipDatabase):
    """Seed database with demo ships."""
    print("\n🌱 Seeding demo ship data...")
    embedder = EmbeddingClient(
        base_url=cfg.EMBED_BASE_URL, api_key=cfg.EMBED_API_KEY, model=cfg.EMBED_MODEL
    )

    demo_ships = [
        ("CN-001", "白色船体、蓝色甲板", "大型集装箱货轮，长约300米，船头有中国远洋标志，甲板上堆满彩色集装箱"),
        ("CN-002", "灰色涂装", "海军驱逐舰，约150米长，配备舰炮和导弹发射装置，船尾有直升机停机坪"),
        ("JP-007", "黑色船体、黄色烟囱", "日本籍油轮，船体修长，甲板中央有大型管道和装卸臂"),
        ("KR-015", "白色船体、红色条纹", "韩国客轮，三层甲板，舷侧有大量舷窗，船尾设有车辆跳板"),
        ("US-042", "深灰色涂装", "美国籍散货船，约200米长，船头有大型吊车，干舷较高"),
        ("GB-003", "白色船体、绿色甲板", "英国籍游艇，长约50米，流线型设计，甲板有遮阳棚和游泳平台"),
        ("SG-088", "红色船体、白色上层建筑", "新加坡拖轮，小型但马力强劲，船尾有大型拖缆绞车"),
        ("DE-019", "蓝白相间涂装", "德国籍滚装船，船尾有巨大的跳板门，用于装卸车辆和重型设备"),
    ]

    for sid, color, desc in demo_ships:
        emb = embedder.embed_ship_description(color, desc)
        db.add_ship(sid, color, desc, emb)

    print(f"✅ Seeded {len(demo_ships)} demo ships.")


# ─── Interactive Mode ────────────────────────────────────────────

def interactive_mode():
    """Interactive chat mode."""
    print("\n🚢 Ship RAG System — Interactive Mode")
    print("Commands: detect <image>, list, add, quit")
    db = ShipDatabase(db_path=cfg.DB_PATH)

    while True:
        try:
            cmd = input("\nship-rag> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not cmd:
            continue
        if cmd in ("quit", "exit", "q"):
            break

        parts = cmd.split(maxsplit=1)
        action = parts[0].lower()

        if action == "detect" and len(parts) > 1:
            pipeline(parts[1])
        elif action == "list":
            for sid, info in db.ships.items():
                print(f"  • {sid}: {info['color']} — {info['description'][:60]}")
        elif action == "add":
            sn = input("  Side number: ").strip()
            cl = input("  Color: ").strip()
            ds = input("  Description: ").strip()
            embedder = EmbeddingClient(
                base_url=cfg.EMBED_BASE_URL, api_key=cfg.EMBED_API_KEY, model=cfg.EMBED_MODEL
            )
            emb = embedder.embed_ship_description(cl, ds)
            db.add_ship(sn, cl, ds, emb)
        else:
            print("Unknown command. Try: detect <image>, list, add, quit")


# ─── Main ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ship RAG Identification System")
    parser.add_argument("--image", type=str, help="Path to ship image for detection")
    parser.add_argument("--add-to-db", action="store_true",
                        help="Add recognised ship to database after identification")
    parser.add_argument("--interactive", action="store_true",
                        help="Enter interactive mode")
    parser.add_argument("--manage-db", type=str, choices=["add", "list", "remove", "seed"],
                        help="Database management action")
    parser.add_argument("--side-number", type=str, default="", help="Ship side number")
    parser.add_argument("--color", type=str, default="", help="Ship color")
    parser.add_argument("--description", type=str, default="", help="Ship description")
    parser.add_argument("--config", type=str, help="Path to custom config module")

    args = parser.parse_args()

    # Override config if custom path provided
    if args.config:
        import importlib.util
        spec = importlib.util.spec_from_file_location("config", args.config)
        custom_cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(custom_cfg)
        for key in dir(custom_cfg):
            if not key.startswith("_"):
                setattr(cfg, key, getattr(custom_cfg, key))

    if args.interactive:
        interactive_mode()
    elif args.image:
        pipeline(args.image, add_to_db=args.add_to_db)
    elif args.manage_db:
        manage_db(args.manage_db, args.side_number, args.color, args.description)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
