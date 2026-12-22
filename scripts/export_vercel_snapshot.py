#!/usr/bin/env python3
"""Export artists, predictions, and history from SQLite for Vercel standalone deploy."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "backend"))

from edizione import metadati  # noqa: E402

DEFAULT_DB_PATH = ROOT_DIR / "db" / "fantasanremo.db"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "frontend" / "public" / "data" / "vercel_snapshot.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a static JSON snapshot consumed by the frontend when "
            "VITE_API_MODE=local."
        )
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSON file path",
    )
    return parser.parse_args()


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    # le colonne JSON arrivano da sqlite come testo
    return {
        key: json.loads(row[key]) if key in ("foto", "motivi") and row[key] else row[key]
        for key in row.keys()
    }


def main() -> int:
    args = parse_args()
    db_path = args.db.resolve()
    output_path = args.output.resolve()

    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    try:
        artists_rows = conn.execute("SELECT * FROM artisti ORDER BY nome COLLATE NOCASE").fetchall()
        predizioni = {
            row["artista_id"]: row_to_dict(row) for row in conn.execute("SELECT * FROM predizioni")
        }

        history_rows = conn.execute(
            """
            SELECT
              id,
              artista_id,
              anno,
              punteggio_finale,
              posizione,
              quotazione_baudi
            FROM edizioni_fantasanremo
            ORDER BY artista_id ASC, anno ASC
            """
        ).fetchall()
    finally:
        conn.close()

    history_by_artist: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in history_rows:
        entry = row_to_dict(row)
        artist_id = int(entry["artista_id"])
        history_by_artist[artist_id].append(entry)

    artists = [
        {
            **row_to_dict(row),
            "debuttante": bool(row["debuttante"]),
            "predizione": {
                **predizioni[row["id"]],
                "senza_dati": bool(predizioni[row["id"]]["senza_dati"]),
            }
            if row["id"] in predizioni
            else None,
            "edizioni_fantasanremo": history_by_artist.get(row["id"], []),
        }
        for row in artists_rows
    ]

    snapshot = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "source_db": db_path.name,
        "edizione": metadati(),
        "artisti": artists,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Snapshot exported: {output_path}")
    print(f"Artists: {len(artists)}")
    print(f"History rows: {len(history_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
