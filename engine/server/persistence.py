"""
SQLite persistence for game and user storage.

Provides durable storage for games and user accounts.
"""

import gzip
import hashlib
import json
import os
import secrets
import sqlite3
import threading
import zlib
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from razzle.core.state import GameState


# Default database location - use persistent data dir if it exists (Docker volume),
# otherwise fall back to the server directory (local dev).
_DATA_DIR = Path(__file__).parent / "data"
if _DATA_DIR.is_dir():
    DEFAULT_DB_PATH = _DATA_DIR / "games.db"
else:
    DEFAULT_DB_PATH = Path(__file__).parent / "games.db"

# Self-play training games live in their own database next to games.db
# (training.db), stored zlib-compressed, plus an append-only daily JSONL.gz
# archive (training_archive/). They're the valuable, hard-to-regenerate
# resource, but they shouldn't bloat games.db or its daily backups. Archive
# files are immutable once their day is over, so they can be offloaded (e.g.
# rclone to Google Drive) and deleted locally. Paths derive from
# DEFAULT_DB_PATH at call time so tests that patch it stay isolated.
_archive_lock = threading.Lock()


def training_db_path() -> Path:
    return DEFAULT_DB_PATH.parent / "training.db"


def training_archive_dir() -> Path:
    return DEFAULT_DB_PATH.parent / "training_archive"


def _ensure_selfplay_schema(conn) -> None:
    # WAL: readers (exports, dashboard, trainer fetches) don't block game inserts. In the
    # default rollback-journal mode a 2-minute export locked out self-play submissions
    # ("database is locked", lost games). The mode is stored in the file; setting it is
    # a no-op once enabled. Only training.db: games.db backups copy the bare file.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS selfplay_games (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            worker_id TEXT NOT NULL,
            model_version TEXT,
            run_name TEXT,
            result REAL NOT NULL,
            num_moves INTEGER NOT NULL,
            status TEXT DEFAULT 'pending',
            created_at TEXT NOT NULL,
            data BLOB NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_selfplay_status ON selfplay_games(status, id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_selfplay_run ON selfplay_games(run_name)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_selfplay_worker ON selfplay_games(worker_id)")
    # Covers the dashboard's per-worker count + last-seen (without it: a full 3 GB scan).
    conn.execute("CREATE INDEX IF NOT EXISTS idx_selfplay_worker_created ON selfplay_games(worker_id, created_at)")


def _run_name(model_version: Optional[str]) -> str:
    if model_version and "_iter_" in model_version:
        return model_version.split("_iter_")[0]
    return ""


def _pack_game(moves: list, visit_counts: list, search_values: Optional[list] = None) -> bytes:
    d = {"moves": moves, "visit_counts": visit_counts}
    if search_values is not None:
        d["search_values"] = search_values
    return zlib.compress(json.dumps(d).encode(), 6)


def _unpack_game(blob: bytes) -> tuple[list, list, Optional[list]]:
    """(moves, visit_counts, search_values); search_values is None for older games."""
    d = json.loads(zlib.decompress(blob))
    return d["moves"], d["visit_counts"], d.get("search_values")


def _archive_game(record: dict) -> None:
    """Append one game to today's archive file (multi-member gzip; readable by gzip.open/zcat)."""
    d = training_archive_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"selfplay_{datetime.utcnow().strftime('%Y%m%d')}.jsonl.gz"
    line = (json.dumps(record) + "\n").encode()
    with _archive_lock, gzip.open(path, "ab") as f:
        f.write(line)


# Password hashing configuration
HASH_ITERATIONS = 100000
HASH_ALGORITHM = 'sha256'


def init_db(db_path: Path = None) -> None:
    """Initialize the database schema."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        # Users table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                display_name TEXT,
                created_at TEXT NOT NULL,
                last_login_at TEXT,
                is_active INTEGER DEFAULT 1
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_username ON users(username)")

        # Games table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS games (
                game_id TEXT PRIMARY KEY,
                player1_type TEXT NOT NULL DEFAULT 'human',
                player2_type TEXT NOT NULL DEFAULT 'ai',
                ai_simulations INTEGER NOT NULL DEFAULT 800,
                state_json TEXT NOT NULL,
                moves_json TEXT NOT NULL DEFAULT '[]',
                move_timestamps_json TEXT DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        # Migrations for existing databases
        migrations = [
            ("ALTER TABLE games ADD COLUMN moves_json TEXT NOT NULL DEFAULT '[]'", None),
            ("ALTER TABLE games ADD COLUMN player1_user_id TEXT", None),
            ("ALTER TABLE games ADD COLUMN player2_user_id TEXT", None),
            ("ALTER TABLE games ADD COLUMN ai_model_version TEXT", None),
            ("ALTER TABLE games ADD COLUMN bot_type TEXT DEFAULT 'mcts'", None),
            ("ALTER TABLE games ADD COLUMN move_timestamps_json TEXT DEFAULT '[]'", None),
            ("ALTER TABLE games ADD COLUMN client_type TEXT", None),
            ("ALTER TABLE games ADD COLUMN resigned_by INTEGER", None),
        ]
        for sql, _ in migrations:
            try:
                conn.execute(sql)
            except sqlite3.OperationalError:
                pass  # Column already exists

        # Indexes for user lookups
        conn.execute("CREATE INDEX IF NOT EXISTS idx_games_player1 ON games(player1_user_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_games_player2 ON games(player2_user_id)")

        # Training games from self-play workers
        conn.execute("""
            CREATE TABLE IF NOT EXISTS training_games (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                worker_id TEXT NOT NULL,
                moves TEXT NOT NULL,
                result REAL NOT NULL,
                visit_counts TEXT NOT NULL,
                model_version TEXT,
                status TEXT DEFAULT 'pending',
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_training_games_status ON training_games(status)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_training_games_created ON training_games(created_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_training_games_worker ON training_games(worker_id)")

        # Model checkpoints
        conn.execute("""
            CREATE TABLE IF NOT EXISTS training_models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT UNIQUE NOT NULL,
                iteration INTEGER NOT NULL,
                games_trained_on INTEGER,
                final_loss REAL,
                final_policy_loss REAL,
                final_value_loss REAL,
                file_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_training_models_iteration ON training_models(iteration)")

        # Training metrics history
        conn.execute("""
            CREATE TABLE IF NOT EXISTS training_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                iteration INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                -- Policy metrics
                policy_top1_accuracy REAL,
                policy_top3_accuracy REAL,
                policy_entropy REAL,
                policy_legal_mass REAL,
                policy_ebf REAL,
                policy_confidence REAL,
                -- Value metrics (validation - computed before training)
                value_mean REAL,
                value_std REAL,
                value_extremity REAL,
                value_mse REAL,
                value_sign_accuracy REAL,
                value_calibration_error REAL,
                -- Pass metrics
                pass_decision_rate REAL,
                -- Loss metrics
                loss_total REAL,
                loss_policy REAL,
                loss_value REAL,
                loss_difficulty REAL,
                loss_illegal_penalty REAL,
                -- Game stats
                num_games INTEGER,
                num_examples INTEGER,
                avg_game_length REAL,
                -- Meta
                learning_rate REAL,
                model_version TEXT,
                train_time_sec REAL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_training_metrics_iteration ON training_metrics(iteration)")

        # Arena matches table - results of model vs model matches
        conn.execute("""
            CREATE TABLE IF NOT EXISTS arena_matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model1_version TEXT NOT NULL,
                model2_version TEXT NOT NULL,
                model1_wins INTEGER NOT NULL DEFAULT 0,
                model2_wins INTEGER NOT NULL DEFAULT 0,
                draws INTEGER NOT NULL DEFAULT 0,
                simulations INTEGER NOT NULL DEFAULT 200,
                created_at TEXT NOT NULL,
                UNIQUE(model1_version, model2_version, simulations)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_arena_matches_model1 ON arena_matches(model1_version)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_arena_matches_model2 ON arena_matches(model2_version)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_arena_matches_sims ON arena_matches(simulations)")

        # Arena ratings table - ELO ratings per model per simulation count
        conn.execute("""
            CREATE TABLE IF NOT EXISTS arena_ratings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version TEXT NOT NULL,
                iteration INTEGER NOT NULL,
                simulations INTEGER NOT NULL DEFAULT 800,
                elo_rating REAL NOT NULL DEFAULT 1000.0,
                games_played INTEGER NOT NULL DEFAULT 0,
                last_updated TEXT NOT NULL,
                UNIQUE(model_version, simulations)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_arena_ratings_version ON arena_ratings(model_version)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_arena_ratings_sims ON arena_ratings(simulations)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_arena_ratings_elo ON arena_ratings(elo_rating DESC)")

        # Trainer state - optimizer state, replay buffer persisted across runs
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trainer_state (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT UNIQUE NOT NULL,
                iteration INTEGER NOT NULL DEFAULT 0,
                total_games_trained INTEGER NOT NULL DEFAULT 0,
                file_path TEXT NOT NULL,
                file_size INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_trainer_state_key ON trainer_state(key)")

        # Training runs: models and metrics carry the run they belong to (the
        # version prefix before "_iter_"), so runs coexist without resets.
        for table in ("training_models", "training_metrics"):
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN run_name TEXT")
            except sqlite3.OperationalError:
                pass  # Column already exists
        for table, col in (("training_models", "version"), ("training_metrics", "model_version")):
            for row in conn.execute(f"SELECT id, {col} FROM {table} WHERE run_name IS NULL").fetchall():
                conn.execute(f"UPDATE {table} SET run_name = ? WHERE id = ?", (_run_name(row[1]), row[0]))
        conn.execute("CREATE INDEX IF NOT EXISTS idx_training_models_run ON training_models(run_name, iteration)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_training_metrics_run ON training_metrics(run_name, iteration)")

        # Players table - unified humans and AI models with ELO ratings
        conn.execute("""
            CREATE TABLE IF NOT EXISTS players (
                player_id TEXT PRIMARY KEY,
                player_type TEXT NOT NULL,
                user_id TEXT,
                model_version TEXT,
                simulations INTEGER,
                display_name TEXT NOT NULL,
                elo_rating REAL NOT NULL DEFAULT 1000.0,
                elo_games_played INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(player_type, model_version, simulations)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_players_type ON players(player_type)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_players_user ON players(user_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_players_elo ON players(elo_rating DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_players_model ON players(model_version)")

        # Add player_id columns to games table (migration)
        games_migrations = [
            "ALTER TABLE games ADD COLUMN player1_player_id TEXT REFERENCES players(player_id)",
            "ALTER TABLE games ADD COLUMN player2_player_id TEXT REFERENCES players(player_id)",
            "ALTER TABLE games ADD COLUMN winner INTEGER",  # 0, 1, or NULL for draw/ongoing
        ]
        for sql in games_migrations:
            try:
                conn.execute(sql)
            except sqlite3.OperationalError:
                pass  # Column already exists

        conn.execute("CREATE INDEX IF NOT EXISTS idx_games_player1_pid ON games(player1_player_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_games_player2_pid ON games(player2_player_id)")

        # Online multiplayer columns
        online_migrations = [
            "ALTER TABLE games ADD COLUMN join_code TEXT",
            "ALTER TABLE games ADD COLUMN online_status TEXT DEFAULT 'local'",
            # Values: 'local', 'waiting', 'playing', 'finished', 'abandoned'
        ]
        for sql in online_migrations:
            try:
                conn.execute(sql)
                conn.commit()  # Commit each migration separately
            except sqlite3.OperationalError as e:
                if "duplicate column" in str(e).lower():
                    pass  # Column already exists
                else:
                    # Log but continue - might be other issues
                    print(f"Migration warning: {e}")

        # Create indexes for online columns (wrapped in try/except in case columns don't exist)
        try:
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_games_join_code ON games(join_code)")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("CREATE INDEX IF NOT EXISTS idx_games_online_status ON games(online_status)")
        except sqlite3.OperationalError:
            pass

        # Time control columns for PvP chess clocks
        time_control_migrations = [
            "ALTER TABLE games ADD COLUMN time_control REAL",  # Total seconds per player (NULL = untimed)
            "ALTER TABLE games ADD COLUMN time_remaining_json TEXT",  # JSON [p0_seconds, p1_seconds]
            "ALTER TABLE games ADD COLUMN increment REAL DEFAULT 0.0",  # Seconds added per turn
        ]
        for sql in time_control_migrations:
            try:
                conn.execute(sql)
            except sqlite3.OperationalError:
                pass  # Column already exists

        # Correspondence mode columns
        correspondence_migrations = [
            "ALTER TABLE games ADD COLUMN game_mode TEXT DEFAULT 'realtime'",  # 'realtime' or 'correspondence'
            "ALTER TABLE games ADD COLUMN days_per_move REAL",  # Days allowed per turn
            "ALTER TABLE games ADD COLUMN move_deadline TEXT",  # ISO UTC timestamp when current player's time expires
        ]
        for sql in correspondence_migrations:
            try:
                conn.execute(sql)
            except sqlite3.OperationalError:
                pass  # Column already exists

        # Public lobby column
        try:
            conn.execute("ALTER TABLE games ADD COLUMN is_public INTEGER DEFAULT 0")
        except sqlite3.OperationalError:
            pass  # Column already exists

        # Migration: add new columns if they don't exist
        try:
            conn.execute("ALTER TABLE training_metrics ADD COLUMN value_mse REAL")
        except sqlite3.OperationalError:
            pass  # Column already exists
        try:
            conn.execute("ALTER TABLE training_metrics ADD COLUMN value_sign_accuracy REAL")
        except sqlite3.OperationalError:
            pass  # Column already exists

        # Bug reports
        conn.execute("""
            CREATE TABLE IF NOT EXISTS bug_reports (
                id TEXT PRIMARY KEY,
                game_id TEXT,
                user_id TEXT,
                description TEXT NOT NULL,
                game_state_json TEXT,
                moves_json TEXT,
                game_mode TEXT,
                ai_model TEXT,
                client_info TEXT,
                created_at TEXT NOT NULL
            )
        """)

        # --- Auth enhancement migrations ---
        auth_migrations = [
            "ALTER TABLE users ADD COLUMN email TEXT",
            "ALTER TABLE users ADD COLUMN email_verified INTEGER DEFAULT 0",
            "ALTER TABLE users ADD COLUMN google_id TEXT",
            "ALTER TABLE users ADD COLUMN auth_provider TEXT DEFAULT 'local'",
            "ALTER TABLE users ADD COLUMN apple_id TEXT",
            # Admins see developer options (custom AI model/sims) in the app.
            # Set by hand: UPDATE users SET is_admin = 1 WHERE username = '...'
            "ALTER TABLE users ADD COLUMN is_admin INTEGER DEFAULT 0",
        ]
        for sql in auth_migrations:
            try:
                conn.execute(sql)
            except sqlite3.OperationalError:
                pass  # Column already exists

        # Unique partial indexes for email and google_id (only non-NULL values)
        try:
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email) WHERE email IS NOT NULL")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_google_id ON users(google_id) WHERE google_id IS NOT NULL")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_apple_id ON users(apple_id) WHERE apple_id IS NOT NULL")
        except sqlite3.OperationalError:
            pass

        # Auth tokens table for email verification and password reset
        conn.execute("""
            CREATE TABLE IF NOT EXISTS auth_tokens (
                token TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                token_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used INTEGER DEFAULT 0
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_auth_tokens_user ON auth_tokens(user_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_auth_tokens_type ON auth_tokens(token_type)")

        # --- Account game history ---
        # ai_level: auto-match/preset level the client reported for an AI game
        # (NULL = unknown/custom). finished_at: set once when the game ends.
        history_migrations = [
            "ALTER TABLE games ADD COLUMN ai_level INTEGER",
            "ALTER TABLE games ADD COLUMN finished_at TEXT",
        ]
        for sql in history_migrations:
            try:
                conn.execute(sql)
            except sqlite3.OperationalError:
                pass  # Column already exists

        # Per-account AI difficulty progress, so the auto-match level follows
        # the player across devices. Anonymous players keep it in localStorage.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_ai_progress (
                user_id TEXT PRIMARY KEY,
                current_level INTEGER,
                current_level_updated_at TEXT,
                highest_level_beaten INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
        """)

        conn.commit()


@contextmanager
def get_connection(db_path: Path = None):
    """Get a database connection with proper cleanup."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def state_to_json(state: GameState) -> str:
    """Serialize GameState to JSON string."""
    # Convert all values to Python native types (numpy types aren't JSON serializable)
    data = {
        "pieces": [int(p) for p in state.pieces],
        "balls": [int(b) for b in state.balls],
        "current_player": int(state.current_player),
        "touched_mask": int(state.touched_mask),
        "has_passed": bool(state.has_passed),
        "last_knight_dst": int(state.last_knight_dst) if state.last_knight_dst is not None else -1,
        "ply": int(state.ply),
        # Don't persist history - it's for in-session undo only
    }
    return json.dumps(data)


def state_from_json(json_str: str) -> GameState:
    """Deserialize GameState from JSON string."""
    data = json.loads(json_str)
    state = GameState(
        pieces=data["pieces"],
        balls=data["balls"],
        current_player=data["current_player"],
        touched_mask=data["touched_mask"],
        has_passed=data["has_passed"],
        last_knight_dst=data.get("last_knight_dst", -1),
        ply=data["ply"],
        history=[]  # Fresh history for loaded game
    )
    return state


def save_game(
    game_id: str,
    state: GameState,
    player1_type: str = "human",
    player2_type: str = "ai",
    ai_simulations: int = 800,
    moves: Optional[list[int]] = None,
    player1_user_id: Optional[str] = None,
    player2_user_id: Optional[str] = None,
    ai_model_version: Optional[str] = None,
    bot_type: Optional[str] = None,
    client_type: Optional[str] = None,
    ai_level: Optional[int] = None,
    db_path: Path = None
) -> None:
    """Save or update a game in the database.

    If moves is None, only updates state_json (doesn't overwrite moves_json).
    If moves is provided, updates both state_json and moves_json.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'
    state_json = state_to_json(state)
    # Default bot_type for backward compatibility
    if bot_type is None:
        bot_type = "mcts"

    with get_connection(db_path) as conn:
        if moves is not None:
            # Full insert/update including moves
            moves_json = json.dumps(moves)
            conn.execute("""
                INSERT INTO games (game_id, player1_type, player2_type, ai_simulations, state_json,
                                 moves_json, player1_user_id, player2_user_id, ai_model_version,
                                 bot_type, client_type, ai_level, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    moves_json = excluded.moves_json,
                    updated_at = excluded.updated_at
            """, (game_id, player1_type, player2_type, ai_simulations, state_json, moves_json,
                  player1_user_id, player2_user_id, ai_model_version, bot_type, client_type,
                  ai_level, now, now))
        else:
            # Update state only, don't touch moves_json (for in-game state updates)
            conn.execute("""
                INSERT INTO games (game_id, player1_type, player2_type, ai_simulations, state_json,
                                 moves_json, player1_user_id, player2_user_id, ai_model_version,
                                 bot_type, client_type, ai_level, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, '[]', ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
            """, (game_id, player1_type, player2_type, ai_simulations, state_json,
                  player1_user_id, player2_user_id, ai_model_version, bot_type, client_type,
                  ai_level, now, now))
        conn.commit()


def save_bug_report(
    description: str,
    game_id: Optional[str] = None,
    user_id: Optional[str] = None,
    game_state_json: Optional[str] = None,
    moves_json: Optional[str] = None,
    game_mode: Optional[str] = None,
    ai_model: Optional[str] = None,
    client_info: Optional[str] = None,
    db_path: Path = None,
) -> str:
    """Save a bug report and return its ID."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    import uuid
    report_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat() + 'Z'
    with get_connection(db_path) as conn:
        conn.execute("""
            INSERT INTO bug_reports (id, game_id, user_id, description, game_state_json,
                                     moves_json, game_mode, ai_model, client_info, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (report_id, game_id, user_id, description, game_state_json,
              moves_json, game_mode, ai_model, client_info, now))
        conn.commit()
    return report_id


def append_move(game_id: str, move: int, db_path: Path = None) -> None:
    """Append a move to a game's move history, with timestamp."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        # Get current moves and timestamps
        row = conn.execute(
            "SELECT moves_json, move_timestamps_json FROM games WHERE game_id = ?",
            (game_id,)
        ).fetchone()
        if row is None:
            return

        moves = json.loads(row["moves_json"]) if row["moves_json"] else []
        moves.append(int(move))  # Convert numpy int64 to Python int

        # Append timestamp (handle missing column gracefully)
        timestamps_json = row["move_timestamps_json"] if "move_timestamps_json" in row.keys() else "[]"
        timestamps = json.loads(timestamps_json) if timestamps_json else []
        timestamps.append(now)

        conn.execute(
            "UPDATE games SET moves_json = ?, move_timestamps_json = ?, updated_at = ? WHERE game_id = ?",
            (json.dumps(moves), json.dumps(timestamps), now, game_id)
        )
        conn.commit()


def append_moves(game_id: str, moves: list[int], db_path: Path = None) -> None:
    """Append multiple moves to a game's move history, with timestamps."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT moves_json, move_timestamps_json FROM games WHERE game_id = ?",
            (game_id,)
        ).fetchone()
        if row is None:
            return

        existing_moves = json.loads(row["moves_json"]) if row["moves_json"] else []
        existing_moves.extend(int(m) for m in moves)

        timestamps_json = row["move_timestamps_json"] if "move_timestamps_json" in row.keys() else "[]"
        timestamps = json.loads(timestamps_json) if timestamps_json else []
        timestamps.extend(now for _ in moves)

        conn.execute(
            "UPDATE games SET moves_json = ?, move_timestamps_json = ?, updated_at = ? WHERE game_id = ?",
            (json.dumps(existing_moves), json.dumps(timestamps), now, game_id)
        )
        conn.commit()


def associate_user_with_game(game_id: str, user_id: str, db_path: Path = None) -> bool:
    """
    Associate a user with a game if not already associated.

    This allows users who log in after starting a game to still have
    the game counted as theirs. The user takes the human seat: player 1,
    unless player 1 is the AI (human playing red), in which case player 2.
    Online games (both seats human, assigned at create/join) are untouched
    because their player 1 seat is always filled or reserved.

    Returns True if the association was made, False if already associated.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        row = conn.execute(
            """SELECT player1_type, player2_type, player1_user_id, player2_user_id,
                      online_status
               FROM games WHERE game_id = ?""",
            (game_id,)
        ).fetchone()

        if row is None:
            return False
        if (row["online_status"] or "local") != "local":
            return False
        if user_id in (row["player1_user_id"], row["player2_user_id"]):
            return False

        if row["player1_type"] == "ai" and row["player2_type"] == "human":
            column, current = "player2_user_id", row["player2_user_id"]
        else:
            column, current = "player1_user_id", row["player1_user_id"]

        # Only update if not already set
        if current is None:
            conn.execute(
                f"UPDATE games SET {column} = ? WHERE game_id = ?",
                (user_id, game_id)
            )
            conn.commit()
            return True

        return False


def record_game_finished(
    game_id: str,
    winner: Optional[int],
    resigned_by: Optional[int] = None,
    db_path: Path = None
) -> bool:
    """Record a game's final result (winner: 0/1, None = draw) and finish time.

    Idempotent: finished_at keeps its first value. Returns True if updated.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'
    with get_connection(db_path) as conn:
        cursor = conn.execute("""
            UPDATE games
            SET winner = ?,
                resigned_by = COALESCE(?, resigned_by),
                finished_at = COALESCE(finished_at, ?),
                updated_at = ?
            WHERE game_id = ?
        """, (winner, resigned_by, now, now, game_id))
        conn.commit()
        return cursor.rowcount > 0


def clear_game_result(game_id: str, db_path: Path = None) -> None:
    """Undo a recorded result (a finished local game was taken back with undo)."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE games SET winner = NULL, finished_at = NULL WHERE game_id = ?",
            (game_id,)
        )
        conn.commit()


def pop_move(game_id: str, db_path: Path = None) -> Optional[int]:
    """Remove and return the last move from a game's history (for undo)."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        row = conn.execute("SELECT moves_json FROM games WHERE game_id = ?", (game_id,)).fetchone()
        if row is None:
            return None

        moves = json.loads(row["moves_json"]) if row["moves_json"] else []
        if not moves:
            return None

        removed_move = moves.pop()

        conn.execute(
            "UPDATE games SET moves_json = ?, updated_at = ? WHERE game_id = ?",
            (json.dumps(moves), now, game_id)
        )
        conn.commit()
        return removed_move


def save_time_remaining(game_id: str, time_remaining: list[float], db_path: Path = None) -> None:
    """Persist time remaining for both players."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE games SET time_remaining_json = ?, updated_at = ? WHERE game_id = ?",
            (json.dumps(time_remaining), now, game_id)
        )
        conn.commit()


def load_game(game_id: str, db_path: Path = None) -> Optional[dict]:
    """
    Load a game from the database.

    Returns dict with keys: game_id, player1_type, player2_type, ai_simulations, state, moves, bot_type
    Or None if not found.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM games WHERE game_id = ?", (game_id,)
        ).fetchone()

        if row is None:
            return None

        # Handle missing columns (old databases)
        moves_json = row["moves_json"] if "moves_json" in row.keys() else "[]"
        bot_type = row["bot_type"] if "bot_type" in row.keys() else "mcts"
        time_control = row["time_control"] if "time_control" in row.keys() else None
        time_remaining_json = row["time_remaining_json"] if "time_remaining_json" in row.keys() else None
        increment = row["increment"] if "increment" in row.keys() else 0.0
        game_mode = row["game_mode"] if "game_mode" in row.keys() else "realtime"
        days_per_move = row["days_per_move"] if "days_per_move" in row.keys() else None
        move_deadline = row["move_deadline"] if "move_deadline" in row.keys() else None
        move_timestamps_json = row["move_timestamps_json"] if "move_timestamps_json" in row.keys() else "[]"

        return {
            "game_id": row["game_id"],
            "player1_type": row["player1_type"],
            "player2_type": row["player2_type"],
            "ai_simulations": row["ai_simulations"],
            "state": state_from_json(row["state_json"]),
            "moves": json.loads(moves_json) if moves_json else [],
            "move_timestamps": json.loads(move_timestamps_json) if move_timestamps_json else [],
            "bot_type": bot_type or "mcts",  # Default for null values
            "time_control": time_control,
            "time_remaining": json.loads(time_remaining_json) if time_remaining_json else None,
            "increment": increment or 0.0,
            "game_mode": game_mode or "realtime",
            "days_per_move": days_per_move,
            "move_deadline": move_deadline,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }


def load_all_games(db_path: Path = None, active_within_days: Optional[float] = None) -> list[dict]:
    """Load games from the database.

    With active_within_days, only unfinished games updated within that window
    are returned (the ones worth restoring into memory on startup). Finished
    games are kept forever as history, so loading them all would grow
    without bound.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        if active_within_days is None:
            rows = conn.execute("SELECT * FROM games ORDER BY updated_at DESC").fetchall()
        else:
            cutoff = (datetime.utcnow() - timedelta(days=active_within_days)).isoformat() + 'Z'
            rows = conn.execute("""
                SELECT * FROM games
                WHERE updated_at >= ?
                  AND finished_at IS NULL AND winner IS NULL AND resigned_by IS NULL
                  AND COALESCE(online_status, 'local') NOT IN ('finished', 'abandoned')
                ORDER BY updated_at DESC
            """, (cutoff,)).fetchall()

        games = []
        for row in rows:
            # Handle missing columns (old databases)
            moves_json = row["moves_json"] if "moves_json" in row.keys() else "[]"
            bot_type = row["bot_type"] if "bot_type" in row.keys() else "mcts"

            games.append({
                "game_id": row["game_id"],
                "player1_type": row["player1_type"],
                "player2_type": row["player2_type"],
                "ai_simulations": row["ai_simulations"],
                "state": state_from_json(row["state_json"]),
                "moves": json.loads(moves_json) if moves_json else [],
                "bot_type": bot_type or "mcts",  # Default for null values
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            })
        return games


def delete_game(game_id: str, db_path: Path = None) -> bool:
    """Delete a game from the database. Returns True if deleted."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM games WHERE game_id = ?", (game_id,))
        conn.commit()
        return cursor.rowcount > 0


def cleanup_old_games(max_age_days: int = 7, empty_game_max_age_hours: int = 1, db_path: Path = None) -> int:
    """
    Delete empty games only; never a game with moves.

    - Games with no moves older than empty_game_max_age_hours are deleted.
    - Games with any moves are kept: they are players' game history. Their
      result often lives only in state_json (the winner column is unset for
      most local AI games), so "unfinished" can't be judged from columns.
      (This used to delete every game older than 7 days on each server start;
      the 2026-10-03 restart wiped 101 games, restored from backup.)

    max_age_days is accepted for backward compatibility and ignored.

    Returns number of games deleted.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    empty_cutoff = (datetime.utcnow() - timedelta(hours=empty_game_max_age_hours)).isoformat() + 'Z'

    with get_connection(db_path) as conn:
        # Games with moves are never deleted (history).
        old_deleted = 0

        # Delete empty games (no moves) older than the empty game cutoff
        cursor2 = conn.execute(
            "DELETE FROM games WHERE moves_json = '[]' AND updated_at < ?", (empty_cutoff,)
        )
        empty_deleted = cursor2.rowcount

        conn.commit()
        return old_deleted + empty_deleted


def cleanup_stale_waiting_games(max_age_minutes: int = 10, db_path: Path = None) -> int:
    """
    Delete online games that have been waiting for opponents too long.

    Returns number of games deleted.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    cutoff = (datetime.utcnow() - timedelta(minutes=max_age_minutes)).isoformat() + 'Z'

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM games WHERE online_status = 'waiting' AND created_at < ?",
            (cutoff,)
        )
        conn.commit()
        return cursor.rowcount


# --- Password Hashing ---

def hash_password(password: str) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256."""
    salt = secrets.token_hex(16)
    key = hashlib.pbkdf2_hmac(
        HASH_ALGORITHM,
        password.encode('utf-8'),
        salt.encode('utf-8'),
        HASH_ITERATIONS
    )
    return f"{salt}${key.hex()}"


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a password against its hash."""
    try:
        salt, key_hex = password_hash.split('$')
        key = hashlib.pbkdf2_hmac(
            HASH_ALGORITHM,
            password.encode('utf-8'),
            salt.encode('utf-8'),
            HASH_ITERATIONS
        )
        return secrets.compare_digest(key.hex(), key_hex)
    except (ValueError, AttributeError):
        return False


# --- User Management ---

def create_user(
    username: str,
    password: str,
    display_name: Optional[str] = None,
    db_path: Path = None
) -> Optional[dict]:
    """
    Create a new user account.

    Returns user dict on success, None if username already exists.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    user_id = secrets.token_hex(8)
    password_hash = hash_password(password)
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        try:
            conn.execute("""
                INSERT INTO users (user_id, username, password_hash, display_name, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (user_id, username.lower(), password_hash, display_name or username, now))
            conn.commit()
            return {
                "user_id": user_id,
                "username": username.lower(),
                "display_name": display_name or username,
                "created_at": now,
            }
        except sqlite3.IntegrityError:
            return None  # Username already exists


def authenticate_user(
    username: str,
    password: str,
    db_path: Path = None
) -> Optional[dict]:
    """
    Authenticate a user by username and password.

    Returns user dict on success, None on failure.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? AND is_active = 1",
            (username.lower(),)
        ).fetchone()

        if row is None:
            return None

        if not verify_password(password, row["password_hash"]):
            return None

        # Update last login
        now = datetime.utcnow().isoformat() + 'Z'
        conn.execute(
            "UPDATE users SET last_login_at = ? WHERE user_id = ?",
            (now, row["user_id"])
        )
        conn.commit()

        d = _user_dict_from_row(row)
        d["last_login_at"] = now
        return d


def _user_dict_from_row(row) -> dict:
    """Build a user dict from a database row, handling missing columns."""
    keys = row.keys()
    d = {
        "user_id": row["user_id"],
        "username": row["username"],
        "display_name": row["display_name"],
        "created_at": row["created_at"],
        "last_login_at": row["last_login_at"],
    }
    if "email" in keys:
        d["email"] = row["email"]
    if "email_verified" in keys:
        d["email_verified"] = bool(row["email_verified"])
    if "auth_provider" in keys:
        d["auth_provider"] = row["auth_provider"] or "local"
    if "google_id" in keys:
        d["google_id"] = row["google_id"]
    if "apple_id" in keys:
        d["apple_id"] = row["apple_id"]
    d["is_admin"] = bool(row["is_admin"]) if "is_admin" in keys else False
    return d


def get_user_by_id(
    user_id: str,
    db_path: Path = None
) -> Optional[dict]:
    """Get a user by their ID."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE user_id = ? AND is_active = 1",
            (user_id,)
        ).fetchone()

        if row is None:
            return None

        return _user_dict_from_row(row)


def get_user_by_username(
    username: str,
    db_path: Path = None
) -> Optional[dict]:
    """Get a user by their username."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? AND is_active = 1",
            (username.lower(),)
        ).fetchone()

        if row is None:
            return None

        return _user_dict_from_row(row)


# --- Email/OAuth User Management ---

def get_user_by_email(
    email: str,
    db_path: Path = None
) -> Optional[dict]:
    """Get a user by their email address."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ? AND is_active = 1",
            (email.lower(),)
        ).fetchone()
        if row is None:
            return None
        return _user_dict_from_row(row)


def get_user_by_google_id(
    google_id: str,
    db_path: Path = None
) -> Optional[dict]:
    """Get a user by their Google sub ID."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE google_id = ? AND is_active = 1",
            (google_id,)
        ).fetchone()
        if row is None:
            return None
        return _user_dict_from_row(row)


def get_user_by_apple_id(
    apple_id: str,
    db_path: Path = None
) -> Optional[dict]:
    """Get a user by their Apple sub ID."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE apple_id = ? AND is_active = 1",
            (apple_id,)
        ).fetchone()
        if row is None:
            return None
        return _user_dict_from_row(row)


def create_user_apple(
    username: str,
    apple_id: str,
    email: Optional[str] = None,
    display_name: Optional[str] = None,
    db_path: Path = None
) -> Optional[dict]:
    """Create a new user via Sign in with Apple. Password set to sentinel '!oauth!'.

    Email may be None: Apple can relay-hide it, and only provides it on the
    FIRST authorization.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    user_id = secrets.token_hex(8)
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        try:
            conn.execute("""
                INSERT INTO users (user_id, username, password_hash, display_name, created_at,
                                   email, email_verified, apple_id, auth_provider)
                VALUES (?, ?, '!oauth!', ?, ?, ?, ?, ?, 'apple')
            """, (user_id, username.lower(), display_name or username, now,
                  email.lower() if email else None, 1 if email else 0, apple_id))
            conn.commit()
            return {
                "user_id": user_id,
                "username": username.lower(),
                "display_name": display_name or username,
                "created_at": now,
                "last_login_at": None,
                "email": email.lower() if email else None,
                "email_verified": bool(email),
                "auth_provider": "apple",
                "apple_id": apple_id,
            }
        except sqlite3.IntegrityError:
            return None


# Shared App Store review demo accounts: deleting one recreates it empty.
REVIEW_DEMO_USERNAMES = frozenset(
    u.strip().lower() for u in os.environ.get("REVIEW_DEMO_USERNAMES", "appreview").split(",") if u.strip()
)


def delete_user_account(
    user_id: str,
    db_path: Path = None
) -> bool:
    """Soft-delete an account (App Store guideline 5.1.1(v)).

    Deactivates the row and scrubs identifiers so the email / OAuth ids /
    username are freed for reuse (unique partial indexes only cover live
    values). Game history rows keep the user_id for integrity but no longer
    resolve to a live identity.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT user_id, username, password_hash, display_name FROM users"
            " WHERE user_id = ? AND is_active = 1",
            (user_id,)
        ).fetchone()
        if row is None:
            return False
        conn.execute("""
            UPDATE users SET is_active = 0,
                username = 'deleted_' || user_id,
                display_name = 'Deleted Player',
                password_hash = '!deleted!',
                email = NULL,
                email_verified = 0,
                google_id = NULL,
                apple_id = NULL
            WHERE user_id = ?
        """, (user_id,))
        if row["username"] in REVIEW_DEMO_USERNAMES:
            # App Review tests deletion with the shared demo account; give the
            # next review a fresh, empty account with the same sign-in.
            conn.execute("""
                INSERT INTO users (user_id, username, password_hash, display_name, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (secrets.token_hex(8), row["username"], row["password_hash"],
                  row["display_name"], datetime.utcnow().isoformat() + 'Z'))
        conn.commit()
        return True


def link_apple_account(
    user_id: str,
    apple_id: str,
    db_path: Path = None
) -> bool:
    """Link an Apple account to an existing user."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        try:
            conn.execute(
                "UPDATE users SET apple_id = ? WHERE user_id = ?",
                (apple_id, user_id)
            )
            conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False


def create_user_with_email(
    email: str,
    username: str,
    password: str,
    display_name: Optional[str] = None,
    db_path: Path = None
) -> Optional[dict]:
    """Create a new user with email. Returns user dict or None if email/username taken."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    user_id = secrets.token_hex(8)
    password_hash = hash_password(password)
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        try:
            conn.execute("""
                INSERT INTO users (user_id, username, password_hash, display_name, created_at,
                                   email, email_verified, auth_provider)
                VALUES (?, ?, ?, ?, ?, ?, 0, 'local')
            """, (user_id, username.lower(), password_hash, display_name or username, now,
                  email.lower()))
            conn.commit()
            return {
                "user_id": user_id,
                "username": username.lower(),
                "display_name": display_name or username,
                "created_at": now,
                "last_login_at": None,
                "email": email.lower(),
                "email_verified": False,
                "auth_provider": "local",
            }
        except sqlite3.IntegrityError:
            return None


def create_user_oauth(
    username: str,
    email: str,
    google_id: str,
    display_name: Optional[str] = None,
    db_path: Path = None
) -> Optional[dict]:
    """Create a new user via Google OAuth. Password set to sentinel '!oauth!'."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    user_id = secrets.token_hex(8)
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        try:
            conn.execute("""
                INSERT INTO users (user_id, username, password_hash, display_name, created_at,
                                   email, email_verified, google_id, auth_provider)
                VALUES (?, ?, '!oauth!', ?, ?, ?, 1, ?, 'google')
            """, (user_id, username.lower(), display_name or username, now,
                  email.lower(), google_id))
            conn.commit()
            return {
                "user_id": user_id,
                "username": username.lower(),
                "display_name": display_name or username,
                "created_at": now,
                "last_login_at": None,
                "email": email.lower(),
                "email_verified": True,
                "auth_provider": "google",
                "google_id": google_id,
            }
        except sqlite3.IntegrityError:
            return None


def authenticate_user_by_email(
    email: str,
    password: str,
    db_path: Path = None
) -> Optional[dict]:
    """Authenticate a user by email and password."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ? AND is_active = 1",
            (email.lower(),)
        ).fetchone()

        if row is None:
            return None

        if not verify_password(password, row["password_hash"]):
            return None

        now = datetime.utcnow().isoformat() + 'Z'
        conn.execute(
            "UPDATE users SET last_login_at = ? WHERE user_id = ?",
            (now, row["user_id"])
        )
        conn.commit()

        d = _user_dict_from_row(row)
        d["last_login_at"] = now
        return d


def update_user_email(
    user_id: str,
    email: str,
    db_path: Path = None
) -> bool:
    """Add/update email on an existing user. Returns False if email already taken."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        try:
            conn.execute(
                "UPDATE users SET email = ?, email_verified = 0 WHERE user_id = ?",
                (email.lower(), user_id)
            )
            conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False


def set_email_verified(
    user_id: str,
    db_path: Path = None
) -> None:
    """Mark a user's email as verified."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE users SET email_verified = 1 WHERE user_id = ?",
            (user_id,)
        )
        conn.commit()


def update_password(
    user_id: str,
    new_password: str,
    db_path: Path = None
) -> None:
    """Update a user's password hash."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    password_hash = hash_password(new_password)
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE user_id = ?",
            (password_hash, user_id)
        )
        conn.commit()


def link_google_account(
    user_id: str,
    google_id: str,
    db_path: Path = None
) -> bool:
    """Link a Google account to an existing user. Returns False if google_id already linked."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        try:
            conn.execute(
                "UPDATE users SET google_id = ?, auth_provider = 'google' WHERE user_id = ?",
                (google_id, user_id)
            )
            conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False


# --- Auth Tokens ---

def create_auth_token(
    user_id: str,
    token_type: str,
    expires_hours: int = 24,
    db_path: Path = None
) -> str:
    """Create a secure auth token (email verification or password reset)."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    token = secrets.token_urlsafe(32)
    now = datetime.utcnow()
    expires = now + timedelta(hours=expires_hours)

    with get_connection(db_path) as conn:
        conn.execute("""
            INSERT INTO auth_tokens (token, user_id, token_type, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
        """, (token, user_id, token_type, now.isoformat() + 'Z', expires.isoformat() + 'Z'))
        conn.commit()
    return token


def create_auth_code(
    user_id: str,
    token_type: str,
    expires_minutes: int = 15,
    db_path: Path = None
) -> str:
    """Create a 6-digit one-time code, stored as "<user_id>:<code>" so codes only
    need to be unique per user. Returns the code."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    code = f"{secrets.randbelow(10**6):06d}"
    now = datetime.utcnow()
    expires = now + timedelta(minutes=expires_minutes)
    with get_connection(db_path) as conn:
        # One live code per user: a new request retires the old one
        conn.execute(
            "UPDATE auth_tokens SET used = 1 WHERE user_id = ? AND token_type = ? AND used = 0",
            (user_id, token_type),
        )
        conn.execute("""
            INSERT OR REPLACE INTO auth_tokens (token, user_id, token_type, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
        """, (f"{user_id}:{code}", user_id, token_type, now.isoformat() + 'Z', expires.isoformat() + 'Z'))
        conn.commit()
    return code


def retire_auth_codes(user_id: str, token_type: str, db_path: Path = None) -> None:
    """Invalidate a user's live codes (too many wrong guesses)."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE auth_tokens SET used = 1 WHERE user_id = ? AND token_type = ? AND used = 0",
            (user_id, token_type),
        )
        conn.commit()


def validate_auth_token(
    token: str,
    token_type: str,
    db_path: Path = None
) -> Optional[str]:
    """Validate a token. Returns user_id if valid, None otherwise. Marks token as used."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM auth_tokens WHERE token = ? AND token_type = ? AND used = 0 AND expires_at > ?",
            (token, token_type, now)
        ).fetchone()

        if row is None:
            return None

        # Mark as used
        conn.execute("UPDATE auth_tokens SET used = 1 WHERE token = ?", (token,))
        conn.commit()
        return row["user_id"]


def count_recent_tokens(
    user_id: str,
    token_type: str,
    hours: int = 1,
    db_path: Path = None
) -> int:
    """Count tokens created in the last N hours for rate limiting."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    cutoff = (datetime.utcnow() - timedelta(hours=hours)).isoformat() + 'Z'

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) as cnt FROM auth_tokens WHERE user_id = ? AND token_type = ? AND created_at > ?",
            (user_id, token_type, cutoff)
        ).fetchone()
        return row["cnt"]


# --- Game Queries for Browser ---

def list_games(
    player_id: Optional[str] = None,
    status: Optional[str] = None,
    winner: Optional[int] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    page: int = 1,
    per_page: int = 20,
    db_path: Path = None
) -> dict:
    """
    List games with filtering and pagination.

    Returns dict with games list and pagination info.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    conditions = []
    params = []

    if player_id:
        conditions.append("(player1_user_id = ? OR player2_user_id = ? OR g.player1_player_id = ? OR g.player2_player_id = ?)")
        params.extend([player_id, player_id, player_id, player_id])

    if date_from:
        conditions.append("created_at >= ?")
        params.append(date_from)

    if date_to:
        conditions.append("created_at <= ?")
        params.append(date_to)

    # Always exclude games with no moves (never started)
    conditions.append("moves_json IS NOT NULL AND moves_json != '[]' AND length(moves_json) > 2")

    where_clause = " AND ".join(conditions) if conditions else "1=1"

    with get_connection(db_path) as conn:
        # Fetch all matching games (we need to filter by status/winner in Python)
        rows = conn.execute(
            f"""SELECT g.game_id, g.player1_type, g.player2_type, g.player1_user_id, g.player2_user_id,
                       g.state_json, g.moves_json, g.created_at, g.updated_at, g.ai_model_version,
                       g.ai_simulations, g.resigned_by, g.game_mode,
                       u1.username as player1_username, u2.username as player2_username
                FROM games g
                LEFT JOIN users u1 ON g.player1_user_id = u1.user_id
                LEFT JOIN users u2 ON g.player2_user_id = u2.user_id
                WHERE {where_clause.replace('player1_user_id', 'g.player1_user_id').replace('player2_user_id', 'g.player2_user_id').replace('created_at', 'g.created_at')}
                ORDER BY g.updated_at DESC""",
            params
        ).fetchall()

        # Process and filter games
        all_games = []
        for row in rows:
            state = state_from_json(row["state_json"])
            moves_json = row["moves_json"] if row["moves_json"] else "[]"
            moves = json.loads(moves_json)

            # Determine game status and winner from state (a resignation ends
            # the game without a terminal position, as in get_game_record)
            resigned_by = row["resigned_by"]
            game_status = "finished" if (state.is_terminal() or resigned_by is not None) else "playing"
            if game_status == "playing" and _is_stale(row["updated_at"], row["game_mode"]):
                game_status = "abandoned"
            game_winner = (1 - resigned_by) if resigned_by is not None else state.get_winner()

            # Skip games with no moves (never started) - backup check
            if len(moves) == 0:
                continue

            # Apply status/winner filters
            if status and game_status != status:
                continue
            if winner is not None and game_winner != winner:
                continue

            all_games.append({
                "game_id": row["game_id"],
                "player1_type": row["player1_type"],
                "player2_type": row["player2_type"],
                "player1_user_id": row["player1_user_id"],
                "player2_user_id": row["player2_user_id"],
                "player1_username": row["player1_username"],
                "player2_username": row["player2_username"],
                "status": game_status,
                "winner": game_winner,
                "move_count": len(moves),
                "ply": state.ply,
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "ai_model_version": row["ai_model_version"],
                "ai_simulations": row["ai_simulations"],
            })

        # Paginate results
        total = len(all_games)
        offset = (page - 1) * per_page
        games = all_games[offset:offset + per_page]

        return {
            "games": games,
            "total": total,
            "page": page,
            "per_page": per_page,
            "total_pages": (total + per_page - 1) // per_page if total > 0 else 1,
        }


def get_game_full(game_id: str, db_path: Path = None) -> Optional[dict]:
    """
    Get full game data for replay including all moves.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        row = conn.execute(
            """SELECT game_id, player1_type, player2_type, player1_user_id, player2_user_id,
                      state_json, moves_json, created_at, updated_at, ai_model_version,
                      client_type, resigned_by
               FROM games WHERE game_id = ?""",
            (game_id,)
        ).fetchone()

        if row is None:
            return None

        state = state_from_json(row["state_json"])
        moves_json = row["moves_json"] if row["moves_json"] else "[]"
        moves = json.loads(moves_json)

        # Convert moves to algebraic notation
        from razzle.core.moves import move_to_algebraic
        moves_algebraic = [move_to_algebraic(m) for m in moves]

        # Look up player display names
        p1_name = None
        p2_name = None
        if row["player1_user_id"]:
            user = conn.execute("SELECT display_name FROM users WHERE user_id = ?", (row["player1_user_id"],)).fetchone()
            if user:
                p1_name = user["display_name"]
        if row["player2_user_id"]:
            user = conn.execute("SELECT display_name FROM users WHERE user_id = ?", (row["player2_user_id"],)).fetchone()
            if user:
                p2_name = user["display_name"]

        # AI name from model version
        if row["player2_type"] == "ai" and row["ai_model_version"]:
            p2_name = f"AI ({row['ai_model_version']})"
        elif row["player2_type"] == "ai":
            p2_name = "AI"

        return {
            "game_id": row["game_id"],
            "player1_type": row["player1_type"],
            "player2_type": row["player2_type"],
            "player1_user_id": row["player1_user_id"],
            "player2_user_id": row["player2_user_id"],
            "player1_name": p1_name,
            "player2_name": p2_name,
            "status": "finished" if (state.is_terminal() or row["resigned_by"] is not None) else "playing",
            "winner": (1 - row["resigned_by"]) if row["resigned_by"] is not None else state.get_winner(),
            "resigned_by": row["resigned_by"],
            "ply": state.ply,
            "moves": moves,
            "moves_algebraic": moves_algebraic,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "ai_model_version": row["ai_model_version"],
            "client_type": row["client_type"],
            "state": state,
        }


# --- Training Data Management ---

# Default models directory
DEFAULT_MODELS_DIR = Path(__file__).parent.parent / "output" / "models"


def save_training_game(
    worker_id: str,
    moves: list[int],
    result: float,
    visit_counts: list[dict[int, int]],
    model_version: Optional[str] = None,
    db_path: Path = None,
    search_values: Optional[list] = None,
) -> int:
    """
    Save a training game from a self-play worker.

    search_values: per-move root search value from the side to move (None entries for
    unsearched moves); used by the trainer as a value target alongside the outcome.

    Returns the game ID.
    """
    if db_path is None:
        db_path = training_db_path()
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        _ensure_selfplay_schema(conn)
        cursor = conn.execute("""
            INSERT INTO selfplay_games (worker_id, model_version, run_name, result, num_moves, status, created_at, data)
            VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)
        """, (worker_id, model_version, _run_name(model_version), result, len(moves), now,
              _pack_game(moves, visit_counts, search_values)))
        conn.commit()
        game_id = cursor.lastrowid

    try:
        _archive_game({"id": game_id, "worker_id": worker_id, "model": model_version, "created_at": now,
                       "moves": moves, "result": result, "visit_counts": visit_counts,
                       **({"search_values": search_values} if search_values is not None else {})})
    except Exception as e:   # never lose the DB write over an archive hiccup
        print(f"[persistence] training archive append failed: {e}")
    return game_id


def get_pending_training_games(
    limit: int = 100,
    mark_used: bool = True,
    run: Optional[str] = None,
    db_path: Path = None
) -> tuple[list[dict], int]:
    """
    Fetch pending training games.

    Args:
        limit: Maximum number of games to return
        mark_used: If True, atomically mark returned games as 'used'
        run: Only games played by this run's models (None = any run)

    Returns:
        Tuple of (list of games, total pending count)
    """
    if db_path is None:
        db_path = training_db_path()

    with get_connection(db_path) as conn:
        _ensure_selfplay_schema(conn)
        where, args = "status = 'pending'", []
        if run is not None:
            where += " AND run_name = ?"
            args.append(run)
        total_pending = conn.execute(
            f"SELECT COUNT(*) as count FROM selfplay_games WHERE {where}", args
        ).fetchone()["count"]

        rows = conn.execute(f"""
            SELECT id, worker_id, data, result, model_version, created_at
            FROM selfplay_games
            WHERE {where}
            ORDER BY id ASC
            LIMIT ?
        """, (*args, limit)).fetchall()

        games = []
        game_ids = []
        for row in rows:
            moves, visit_counts, search_values = _unpack_game(row["data"])
            games.append({
                "id": row["id"],
                "worker_id": row["worker_id"],
                "moves": moves,
                "result": row["result"],
                "visit_counts": visit_counts,
                "search_values": search_values,
                "model_version": row["model_version"],
                "created_at": row["created_at"],
            })
            game_ids.append(row["id"])

        if mark_used and game_ids:
            placeholders = ",".join("?" * len(game_ids))
            conn.execute(
                f"UPDATE selfplay_games SET status = 'used' WHERE id IN ({placeholders})",
                game_ids
            )
            conn.commit()

        return games, total_pending


def get_all_training_games(
    limit: int = 500,
    offset: int = 0,
    db_path: Path = None
) -> tuple[list[dict], int]:
    """
    Fetch all training games for analysis (both pending and used).

    Args:
        limit: Maximum number of games to return
        offset: Number of games to skip

    Returns:
        Tuple of (list of games, total count)
    """
    if db_path is None:
        db_path = training_db_path()

    with get_connection(db_path) as conn:
        _ensure_selfplay_schema(conn)
        total = conn.execute("SELECT COUNT(*) FROM selfplay_games").fetchone()[0]
        rows = conn.execute("""
            SELECT id, worker_id, data, result, model_version, created_at
            FROM selfplay_games
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """, (limit, offset)).fetchall()

        games = []
        for row in rows:
            moves, visit_counts, search_values = _unpack_game(row["data"])
            games.append({
                "id": row["id"],
                "worker_id": row["worker_id"],
                "moves": moves,
                "result": row["result"],
                "visit_counts": visit_counts,
                "search_values": search_values,
                "model_version": row["model_version"],
                "created_at": row["created_at"],
            })

        return games, total


def get_training_games_stats(db_path: Path = None) -> dict:
    """Get statistics about training games."""
    if db_path is None:
        db_path = training_db_path()

    with get_connection(db_path) as conn:
        _ensure_selfplay_schema(conn)
        rows = conn.execute("""
            SELECT status, COUNT(*) as count FROM selfplay_games GROUP BY status
        """).fetchall()
        status_counts = {row["status"]: row["count"] for row in rows}

        rows = conn.execute("""
            SELECT worker_id, COUNT(*) as count, MAX(created_at) as last_seen
            FROM selfplay_games GROUP BY worker_id
        """).fetchall()
        worker_counts = {row["worker_id"]: row["count"] for row in rows}
        worker_last_seen = {row["worker_id"]: row["last_seen"] for row in rows}

        return {
            "total": sum(status_counts.values()),
            "pending": status_counts.get("pending", 0),
            "used": status_counts.get("used", 0),
            "by_worker": worker_counts,
            "worker_last_seen": worker_last_seen,
        }


def get_total_games_trained(run: Optional[str] = None, db_path: Path = None) -> int:
    """Get the total number of games a run has trained on (default: the current run).

    Computed from the training_metrics table which stores num_games per iteration.
    This is the authoritative source, surviving trainer restarts.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    if run is None:
        run = get_current_training_run(db_path)

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(num_games), 0) as total FROM training_metrics WHERE run_name = ?",
            (run,),
        ).fetchone()
        return row["total"]


def get_current_training_run(db_path: Path = None) -> str:
    """The run of the most recently uploaded model ("" if none).

    Uploading <run>_iter_000 makes <run> current: workers then play its
    latest model, and the dashboard shows its history.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT run_name FROM training_models ORDER BY created_at DESC, id DESC LIMIT 1"
        ).fetchone()
        return (row["run_name"] or "") if row else ""


def list_training_runs(db_path: Path = None) -> list[dict]:
    """Every run with stored models, most recently active first."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        rows = conn.execute("""
            SELECT run_name, COUNT(*) AS models, MAX(iteration) AS latest_iteration,
                   MIN(created_at) AS started_at, MAX(created_at) AS updated_at
            FROM training_models GROUP BY run_name ORDER BY MAX(created_at) DESC
        """).fetchall()
        return [{
            "run_name": row["run_name"] or "",
            "models": row["models"],
            "latest_iteration": row["latest_iteration"],
            "started_at": row["started_at"],
            "updated_at": row["updated_at"],
        } for row in rows]


def save_training_model(
    version: str,
    iteration: int,
    file_path: str,
    games_trained_on: Optional[int] = None,
    final_loss: Optional[float] = None,
    final_policy_loss: Optional[float] = None,
    final_value_loss: Optional[float] = None,
    db_path: Path = None
) -> int:
    """
    Save a training model checkpoint record.

    Returns the model ID.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        cursor = conn.execute("""
            INSERT INTO training_models
                (version, iteration, games_trained_on, final_loss, final_policy_loss, final_value_loss, file_path, created_at, run_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(version) DO UPDATE SET
                games_trained_on = excluded.games_trained_on,
                final_loss = excluded.final_loss,
                final_policy_loss = excluded.final_policy_loss,
                final_value_loss = excluded.final_value_loss,
                file_path = excluded.file_path
        """, (version, iteration, games_trained_on, final_loss, final_policy_loss, final_value_loss, file_path, now,
              _run_name(version)))
        conn.commit()
        return cursor.lastrowid


def get_latest_training_model(run: Optional[str] = None, db_path: Path = None) -> Optional[dict]:
    """Get a run's highest-iteration model (default: the current run)."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    if run is None:
        run = get_current_training_run(db_path)

    with get_connection(db_path) as conn:
        row = conn.execute("""
            SELECT * FROM training_models WHERE COALESCE(run_name, '') = ?
            ORDER BY iteration DESC, id DESC LIMIT 1
        """, (run,)).fetchone()

        if row is None:
            return None

        return {
            "id": row["id"],
            "version": row["version"],
            "iteration": row["iteration"],
            "games_trained_on": row["games_trained_on"],
            "final_loss": row["final_loss"],
            "final_policy_loss": row["final_policy_loss"],
            "final_value_loss": row["final_value_loss"],
            "file_path": row["file_path"],
            "created_at": row["created_at"],
        }


def get_training_model_by_version(version: str, db_path: Path = None) -> Optional[dict]:
    """Get a specific training model by version."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        row = conn.execute("""
            SELECT * FROM training_models WHERE version = ?
        """, (version,)).fetchone()

        if row is None:
            return None

        return {
            "id": row["id"],
            "version": row["version"],
            "iteration": row["iteration"],
            "games_trained_on": row["games_trained_on"],
            "final_loss": row["final_loss"],
            "final_policy_loss": row["final_policy_loss"],
            "final_value_loss": row["final_value_loss"],
            "file_path": row["file_path"],
            "created_at": row["created_at"],
        }


def list_training_models(limit: int = 50, run: Optional[str] = None, db_path: Path = None) -> list[dict]:
    """List a run's models, highest iteration first (run=None: every run, newest first)."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        if run is None:
            rows = conn.execute("""
                SELECT * FROM training_models ORDER BY created_at DESC, id DESC LIMIT ?
            """, (limit,)).fetchall()
        else:
            rows = conn.execute("""
                SELECT * FROM training_models WHERE COALESCE(run_name, '') = ?
                ORDER BY iteration DESC LIMIT ?
            """, (run, limit)).fetchall()

        return [{
            "id": row["id"],
            "version": row["version"],
            "iteration": row["iteration"],
            "games_trained_on": row["games_trained_on"],
            "final_loss": row["final_loss"],
            "final_policy_loss": row["final_policy_loss"],
            "final_value_loss": row["final_value_loss"],
            "file_path": row["file_path"],
            "created_at": row["created_at"],
        } for row in rows]


def clear_training_data(run: Optional[str] = None, db_path: Path = None) -> dict:
    """Reset training state before a run.

    run=None: retires the whole pending self-play queue (status -> 'archived';
    games are kept) and the unscoped trainer state. Model and metric records
    are kept: they're each run's history, and the next run becomes current
    when its <run>_iter_000 is uploaded.

    run=X: restarts run X. Retires X's pending games and removes X's model,
    metric and trainer-state records (state keys "X.<key>").

    Model .pt files and self-play games always stay on disk: earlier resets
    that deleted them lost irreplaceable models and games.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path.parent / "training.db") as tconn:
        _ensure_selfplay_schema(tconn)
        if run is None:
            games_count = tconn.execute(
                "UPDATE selfplay_games SET status = 'archived' WHERE status = 'pending'").rowcount
        else:
            games_count = tconn.execute(
                "UPDATE selfplay_games SET status = 'archived' WHERE status = 'pending' AND run_name = ?",
                (run,)).rowcount
        tconn.commit()

    with get_connection(db_path) as conn:
        models_count = metrics_count = 0
        if run is not None:
            models_count = conn.execute(
                "DELETE FROM training_models WHERE COALESCE(run_name, '') = ?", (run,)).rowcount
            metrics_count = conn.execute(
                "DELETE FROM training_metrics WHERE COALESCE(run_name, '') = ?", (run,)).rowcount
            prefix = run + "."
            state_where, state_args = "substr(key, 1, ?) = ?", (len(prefix), prefix)
        else:
            state_where, state_args = "instr(key, '.') = 0", ()

        state_rows = conn.execute(
            f"SELECT file_path FROM trainer_state WHERE {state_where}", state_args).fetchall()
        state_files = [row["file_path"] for row in state_rows]
        conn.execute(f"DELETE FROM trainer_state WHERE {state_where}", state_args)
        conn.commit()

    # Trainer state files are scratch (optimizer + replay window); remove them.
    deleted_files = 0
    for file_path in state_files:
        try:
            path = Path(file_path)
            if path.exists():
                path.unlink()
                deleted_files += 1
        except Exception:
            pass

    return {
        "games_deleted": games_count,   # pending games retired to 'archived' (not deleted)
        "models_deleted": models_count,
        "metrics_deleted": metrics_count,
        "trainer_states_deleted": len(state_files),
        "files_deleted": deleted_files,
    }


def migrate_legacy_training_games(src_db: Path = None, dst_db: Path = None,
                                  batch: int = 5000, log=print) -> dict:
    """Copy rows from the legacy training_games table (games.db, JSON text) into
    selfplay_games (training.db, compressed). Keeps ids and status; skips ids
    already copied, so it is safe to re-run. Does NOT delete the legacy rows.
    """
    src_db = src_db or DEFAULT_DB_PATH
    dst_db = dst_db or training_db_path()
    copied = skipped = 0
    with get_connection(src_db) as src, get_connection(dst_db) as dst:
        _ensure_selfplay_schema(dst)
        has_legacy = src.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_games'").fetchone()
        if not has_legacy:
            return {"copied": 0, "skipped": 0}
        last = 0
        while True:
            rows = src.execute("""
                SELECT id, worker_id, moves, result, visit_counts, model_version, status, created_at
                FROM training_games WHERE id > ? ORDER BY id LIMIT ?
            """, (last, batch)).fetchall()
            if not rows:
                break
            for r in rows:
                moves, vcs = json.loads(r["moves"]), json.loads(r["visit_counts"])
                cur = dst.execute("""
                    INSERT OR IGNORE INTO selfplay_games
                        (id, worker_id, model_version, run_name, result, num_moves, status, created_at, data)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (r["id"], r["worker_id"], r["model_version"], _run_name(r["model_version"]),
                      r["result"], len(moves), r["status"] or "used", r["created_at"], _pack_game(moves, vcs)))
                if cur.rowcount:
                    copied += 1
                else:
                    skipped += 1
            dst.commit()
            last = rows[-1]["id"]
            log(f"migrated through id {last} ({copied} copied, {skipped} already present)")
    return {"copied": copied, "skipped": skipped}


# --- Trainer State Management ---

def save_trainer_state_record(
    key: str,
    iteration: int,
    total_games_trained: int,
    file_path: str,
    file_size: int,
    db_path: Path = None
) -> int:
    """
    Save or update a trainer state record.

    Uses INSERT...ON CONFLICT(key) DO UPDATE to upsert.

    Returns the record ID.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        cursor = conn.execute("""
            INSERT INTO trainer_state (key, iteration, total_games_trained, file_path, file_size, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                iteration = excluded.iteration,
                total_games_trained = excluded.total_games_trained,
                file_path = excluded.file_path,
                file_size = excluded.file_size,
                created_at = excluded.created_at
        """, (key, iteration, total_games_trained, file_path, file_size, now))
        conn.commit()
        return cursor.lastrowid


def get_trainer_state_record(key: str, db_path: Path = None) -> Optional[dict]:
    """Get a trainer state record by key. Returns dict or None."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM trainer_state WHERE key = ?", (key,)
        ).fetchone()

        if row is None:
            return None

        return {
            "id": row["id"],
            "key": row["key"],
            "iteration": row["iteration"],
            "total_games_trained": row["total_games_trained"],
            "file_path": row["file_path"],
            "file_size": row["file_size"],
            "created_at": row["created_at"],
        }


def delete_trainer_state_records(db_path: Path = None) -> int:
    """Delete all trainer state records. Returns count of deleted records."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM trainer_state").fetchone()[0]
        conn.execute("DELETE FROM trainer_state")
        conn.commit()
        return count


# --- Training Metrics Management ---

def save_training_metrics(
    iteration: int,
    metrics: dict,
    run: Optional[str] = None,
    db_path: Path = None
) -> int:
    """
    Save training metrics for an iteration.

    Args:
        iteration: Training iteration number
        metrics: Dictionary of metric values

    Returns:
        The metrics record ID.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'
    if run is None:
        version = metrics.get('model_version')
        run = _run_name(version) if version and "_iter_" in version else get_current_training_run(db_path)

    with get_connection(db_path) as conn:
        cursor = conn.execute("""
            INSERT INTO training_metrics (run_name, 
                iteration, timestamp,
                policy_top1_accuracy, policy_top3_accuracy, policy_entropy,
                policy_legal_mass, policy_ebf, policy_confidence,
                value_mean, value_std, value_extremity, value_mse, value_sign_accuracy, value_calibration_error,
                pass_decision_rate,
                loss_total, loss_policy, loss_value, loss_difficulty, loss_illegal_penalty,
                num_games, num_examples, avg_game_length,
                learning_rate, model_version, train_time_sec
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            run, iteration, now,
            metrics.get('policy_top1_accuracy'),
            metrics.get('policy_top3_accuracy'),
            metrics.get('policy_entropy'),
            metrics.get('policy_legal_mass'),
            metrics.get('policy_ebf'),
            metrics.get('policy_confidence'),
            metrics.get('value_mean'),
            metrics.get('value_std'),
            metrics.get('value_extremity'),
            metrics.get('value_mse'),
            metrics.get('value_sign_accuracy'),
            metrics.get('value_calibration_error'),
            metrics.get('pass_decision_rate'),
            metrics.get('loss_total') or metrics.get('loss'),
            metrics.get('loss_policy') or metrics.get('policy_loss'),
            metrics.get('loss_value') or metrics.get('value_loss'),
            metrics.get('loss_difficulty') or metrics.get('difficulty_loss'),
            metrics.get('loss_illegal_penalty') or metrics.get('illegal_penalty'),
            metrics.get('num_games') or metrics.get('games'),
            metrics.get('num_examples') or metrics.get('examples'),
            metrics.get('avg_game_length'),
            metrics.get('learning_rate'),
            metrics.get('model_version'),
            metrics.get('train_time_sec') or metrics.get('train_time'),
        ))
        conn.commit()
        return cursor.lastrowid


def get_training_metrics(
    limit: int = 100,
    offset: int = 0,
    run: Optional[str] = None,
    db_path: Path = None
) -> tuple[list[dict], int]:
    """
    Get training metrics history.

    Args:
        limit: Maximum number of records to return
        offset: Number of records to skip
        run: Training run (default: the current run)

    Returns:
        Tuple of (list of metrics dicts, total count)
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    if run is None:
        run = get_current_training_run(db_path)

    with get_connection(db_path) as conn:
        # Get total count
        total = conn.execute(
            "SELECT COUNT(*) FROM training_metrics WHERE COALESCE(run_name, '') = ?", (run,)
        ).fetchone()[0]

        # Fetch metrics
        rows = conn.execute("""
            SELECT * FROM training_metrics WHERE COALESCE(run_name, '') = ?
            ORDER BY iteration ASC
            LIMIT ? OFFSET ?
        """, (run, limit, offset)).fetchall()

        metrics = []
        for row in rows:
            metrics.append({
                "id": row["id"],
                "iteration": row["iteration"],
                "timestamp": row["timestamp"],
                "policy_top1_accuracy": row["policy_top1_accuracy"],
                "policy_top3_accuracy": row["policy_top3_accuracy"],
                "policy_entropy": row["policy_entropy"],
                "policy_legal_mass": row["policy_legal_mass"],
                "policy_ebf": row["policy_ebf"],
                "policy_confidence": row["policy_confidence"],
                "value_mean": row["value_mean"],
                "value_std": row["value_std"],
                "value_extremity": row["value_extremity"],
                "value_mse": row["value_mse"] if "value_mse" in row.keys() else None,
                "value_sign_accuracy": row["value_sign_accuracy"] if "value_sign_accuracy" in row.keys() else None,
                "value_calibration_error": row["value_calibration_error"],
                "pass_decision_rate": row["pass_decision_rate"],
                "loss_total": row["loss_total"],
                "loss_policy": row["loss_policy"],
                "loss_value": row["loss_value"],
                "loss_difficulty": row["loss_difficulty"],
                "loss_illegal_penalty": row["loss_illegal_penalty"],
                "num_games": row["num_games"],
                "num_examples": row["num_examples"],
                "avg_game_length": row["avg_game_length"],
                "learning_rate": row["learning_rate"],
                "model_version": row["model_version"],
                "train_time_sec": row["train_time_sec"],
            })

        return metrics, total


def get_latest_training_metrics(run: Optional[str] = None, db_path: Path = None) -> Optional[dict]:
    """Get a run's most recent training metrics (default: the current run)."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    if run is None:
        run = get_current_training_run(db_path)

    with get_connection(db_path) as conn:
        row = conn.execute("""
            SELECT * FROM training_metrics WHERE COALESCE(run_name, '') = ?
            ORDER BY iteration DESC LIMIT 1
        """, (run,)).fetchone()

        if row is None:
            return None

        return {
            "id": row["id"],
            "iteration": row["iteration"],
            "timestamp": row["timestamp"],
            "policy_top1_accuracy": row["policy_top1_accuracy"],
            "policy_top3_accuracy": row["policy_top3_accuracy"],
            "policy_entropy": row["policy_entropy"],
            "policy_legal_mass": row["policy_legal_mass"],
            "policy_ebf": row["policy_ebf"],
            "policy_confidence": row["policy_confidence"],
            "value_mean": row["value_mean"],
            "value_std": row["value_std"],
            "value_extremity": row["value_extremity"],
            "value_mse": row["value_mse"] if "value_mse" in row.keys() else None,
            "value_sign_accuracy": row["value_sign_accuracy"] if "value_sign_accuracy" in row.keys() else None,
            "value_calibration_error": row["value_calibration_error"],
            "pass_decision_rate": row["pass_decision_rate"],
            "loss_total": row["loss_total"],
            "loss_policy": row["loss_policy"],
            "loss_value": row["loss_value"],
            "loss_difficulty": row["loss_difficulty"],
            "loss_illegal_penalty": row["loss_illegal_penalty"],
            "num_games": row["num_games"],
            "num_examples": row["num_examples"],
            "avg_game_length": row["avg_game_length"],
            "learning_rate": row["learning_rate"],
            "model_version": row["model_version"],
            "train_time_sec": row["train_time_sec"],
        }


# --- Arena Management ---

def save_arena_match(
    model1_version: str,
    model2_version: str,
    model1_wins: int,
    model2_wins: int,
    draws: int,
    simulations: int = 800,
    db_path: Path = None
) -> int:
    """
    Save or update an arena match result.

    If a match between these two models at this simulation count already exists,
    the results are added to the existing record.

    Returns:
        The match record ID.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        # Check if match already exists
        existing = conn.execute("""
            SELECT id, model1_wins, model2_wins, draws FROM arena_matches
            WHERE model1_version = ? AND model2_version = ? AND simulations = ?
        """, (model1_version, model2_version, simulations)).fetchone()

        if existing:
            # Update existing match
            cursor = conn.execute("""
                UPDATE arena_matches SET
                    model1_wins = model1_wins + ?,
                    model2_wins = model2_wins + ?,
                    draws = draws + ?,
                    created_at = ?
                WHERE id = ?
            """, (model1_wins, model2_wins, draws, now, existing["id"]))
            conn.commit()
            return existing["id"]
        else:
            # Insert new match
            cursor = conn.execute("""
                INSERT INTO arena_matches
                    (model1_version, model2_version, model1_wins, model2_wins, draws, simulations, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (model1_version, model2_version, model1_wins, model2_wins, draws, simulations, now))
            conn.commit()
            return cursor.lastrowid


def get_arena_matches(
    model_version: Optional[str] = None,
    simulations: Optional[int] = None,
    limit: int = 100,
    db_path: Path = None
) -> list[dict]:
    """
    Get arena match history.

    Args:
        model_version: Filter to matches involving this model
        simulations: Filter by simulation count
        limit: Maximum number of matches to return

    Returns:
        List of match dictionaries.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    conditions = []
    params = []

    if model_version:
        conditions.append("(model1_version = ? OR model2_version = ?)")
        params.extend([model_version, model_version])

    if simulations is not None:
        conditions.append("simulations = ?")
        params.append(simulations)

    where_clause = " AND ".join(conditions) if conditions else "1=1"

    with get_connection(db_path) as conn:
        rows = conn.execute(f"""
            SELECT * FROM arena_matches
            WHERE {where_clause}
            ORDER BY created_at DESC
            LIMIT ?
        """, params + [limit]).fetchall()

        return [{
            "id": row["id"],
            "model1_version": row["model1_version"],
            "model2_version": row["model2_version"],
            "model1_wins": row["model1_wins"],
            "model2_wins": row["model2_wins"],
            "draws": row["draws"],
            "simulations": row["simulations"],
            "created_at": row["created_at"],
        } for row in rows]


def get_all_arena_matches(
    simulations: Optional[int] = None,
    db_path: Path = None
) -> list[dict]:
    """
    Get all arena matches for ELO computation.

    Args:
        simulations: Filter by simulation count (None = all)

    Returns:
        List of all match dictionaries.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        if simulations is not None:
            rows = conn.execute("""
                SELECT * FROM arena_matches
                WHERE simulations = ?
                ORDER BY created_at ASC
            """, (simulations,)).fetchall()
        else:
            rows = conn.execute("""
                SELECT * FROM arena_matches
                ORDER BY created_at ASC
            """).fetchall()

        return [{
            "id": row["id"],
            "model1_version": row["model1_version"],
            "model2_version": row["model2_version"],
            "model1_wins": row["model1_wins"],
            "model2_wins": row["model2_wins"],
            "draws": row["draws"],
            "simulations": row["simulations"],
            "created_at": row["created_at"],
        } for row in rows]


def save_arena_rating(
    model_version: str,
    iteration: int,
    elo_rating: float,
    games_played: int,
    simulations: int = 800,
    db_path: Path = None
) -> int:
    """
    Save or update an arena ELO rating.

    Returns:
        The rating record ID.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        cursor = conn.execute("""
            INSERT INTO arena_ratings
                (model_version, iteration, simulations, elo_rating, games_played, last_updated)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_version, simulations) DO UPDATE SET
                elo_rating = excluded.elo_rating,
                games_played = excluded.games_played,
                last_updated = excluded.last_updated
        """, (model_version, iteration, simulations, elo_rating, games_played, now))
        conn.commit()
        return cursor.lastrowid


def get_arena_ratings(
    simulations: Optional[int] = None,
    limit: int = 100,
    db_path: Path = None
) -> list[dict]:
    """
    Get arena ELO ratings sorted by rating (descending).

    Args:
        simulations: Filter by simulation count (None = all)
        limit: Maximum number of ratings to return

    Returns:
        List of rating dictionaries.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        if simulations is not None:
            rows = conn.execute("""
                SELECT * FROM arena_ratings
                WHERE simulations = ?
                ORDER BY elo_rating DESC
                LIMIT ?
            """, (simulations, limit)).fetchall()
        else:
            rows = conn.execute("""
                SELECT * FROM arena_ratings
                ORDER BY elo_rating DESC
                LIMIT ?
            """, (limit,)).fetchall()

        return [{
            "id": row["id"],
            "model_version": row["model_version"],
            "iteration": row["iteration"],
            "simulations": row["simulations"],
            "elo_rating": row["elo_rating"],
            "games_played": row["games_played"],
            "last_updated": row["last_updated"],
        } for row in rows]


def get_arena_rating_by_version(
    model_version: str,
    simulations: int = 800,
    db_path: Path = None
) -> Optional[dict]:
    """
    Get the arena rating for a specific model version at a given simulation count.

    Returns:
        Rating dictionary or None if not found.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        row = conn.execute("""
            SELECT * FROM arena_ratings
            WHERE model_version = ? AND simulations = ?
        """, (model_version, simulations)).fetchone()

        if row is None:
            return None

        return {
            "id": row["id"],
            "model_version": row["model_version"],
            "iteration": row["iteration"],
            "simulations": row["simulations"],
            "elo_rating": row["elo_rating"],
            "games_played": row["games_played"],
            "last_updated": row["last_updated"],
        }


def clear_arena_data(db_path: Path = None) -> dict:
    """
    Clear all arena matches and ratings.

    Returns:
        Dictionary with counts of deleted items.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        matches_count = conn.execute("SELECT COUNT(*) FROM arena_matches").fetchone()[0]
        ratings_count = conn.execute("SELECT COUNT(*) FROM arena_ratings").fetchone()[0]

        conn.execute("DELETE FROM arena_matches")
        conn.execute("DELETE FROM arena_ratings")
        conn.commit()

        return {
            "matches_deleted": matches_count,
            "ratings_deleted": ratings_count,
        }


# --- Online Multiplayer Game Management ---

# Characters to use for join codes (avoid ambiguous ones like O/0, I/1/l)
JOIN_CODE_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def generate_join_code(length: int = 6, db_path: Path = None) -> str:
    """
    Generate a unique 6-character alphanumeric join code.

    Uses characters that are unambiguous (no O/0, I/1/l).
    Keeps generating until a unique code is found.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        for _ in range(100):  # Max attempts to find unique code
            code = ''.join(secrets.choice(JOIN_CODE_CHARS) for _ in range(length))
            existing = conn.execute(
                "SELECT 1 FROM games WHERE join_code = ?", (code,)
            ).fetchone()
            if not existing:
                return code
        raise RuntimeError("Failed to generate unique join code")


def create_online_game(
    host_user_id: str,
    host_color: int = 0,
    time_control: Optional[float] = None,
    increment: float = 0.0,
    game_mode: str = "realtime",
    days_per_move: Optional[float] = None,
    is_public: bool = False,
    client_type: Optional[str] = None,
    db_path: Path = None
) -> dict:
    """
    Create a new online game with a join code.

    Args:
        host_user_id: User ID of the host
        host_color: 0 for blue (player 1), 1 for red (player 2)
        time_control: Total seconds per player (None = untimed)
        increment: Seconds added per turn after first turn
        game_mode: 'realtime' or 'correspondence'
        days_per_move: Days allowed per turn (correspondence only)
        is_public: Whether the game appears in the public lobby

    Returns:
        Dict with game_id, join_code, host_color, status
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    game_id = secrets.token_hex(4)
    join_code = generate_join_code(db_path=db_path)
    now = datetime.utcnow().isoformat() + 'Z'

    state = GameState.new_game()
    state_json = state_to_json(state)

    # Host is player1 if blue, player2 if red
    player1_user_id = host_user_id if host_color == 0 else None
    player2_user_id = host_user_id if host_color == 1 else None

    # Initial time remaining
    time_remaining_json = json.dumps([time_control, time_control]) if time_control else None

    with get_connection(db_path) as conn:
        conn.execute("""
            INSERT INTO games (
                game_id, player1_type, player2_type, ai_simulations,
                state_json, moves_json, player1_user_id, player2_user_id,
                join_code, online_status, time_control, time_remaining_json,
                increment, game_mode, days_per_move, is_public, client_type,
                created_at, updated_at
            )
            VALUES (?, 'human', 'human', 0, ?, '[]', ?, ?, ?, 'waiting', ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (game_id, state_json, player1_user_id, player2_user_id,
              join_code, time_control, time_remaining_json, increment,
              game_mode, days_per_move, 1 if is_public else 0, client_type, now, now))
        conn.commit()

    return {
        "game_id": game_id,
        "join_code": join_code,
        "host_color": host_color,
        "status": "waiting",
    }


def get_public_lobby_games(
    game_mode: Optional[str] = None,
    db_path: Path = None
) -> list[dict]:
    """
    Get public games waiting for opponents.

    Args:
        game_mode: Optional filter - 'realtime' or 'correspondence'

    Returns:
        List of dicts with game info for the lobby display.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        query = """
            SELECT g.game_id, g.join_code, g.game_mode, g.time_control,
                   g.increment, g.days_per_move, g.created_at,
                   g.player1_user_id, g.player2_user_id,
                   COALESCE(u1.display_name, u1.username) as p1_name,
                   COALESCE(u2.display_name, u2.username) as p2_name,
                   u1.username as p1_username, u2.username as p2_username
            FROM games g
            LEFT JOIN users u1 ON g.player1_user_id = u1.user_id
            LEFT JOIN users u2 ON g.player2_user_id = u2.user_id
            WHERE g.is_public = 1 AND g.online_status = 'waiting'
              AND g.created_at > ?
        """
        # Exclude stale waiting games (realtime: 10 min, correspondence: 7 days)
        stale_cutoff = (datetime.utcnow() - timedelta(minutes=10)).isoformat() + 'Z'
        params: list = [stale_cutoff]
        if game_mode:
            query += " AND g.game_mode = ?"
            params.append(game_mode)
        query += " ORDER BY g.created_at ASC"

        rows = conn.execute(query, params).fetchall()

    results = []
    for row in rows:
        # Determine host display name from whichever player slot is filled
        host_name = row["p1_name"] or row["p2_name"]
        host_username = row["p1_username"] or row["p2_username"]
        results.append({
            "game_id": row["game_id"],
            "join_code": row["join_code"],
            "host_display_name": host_name,
            "host_username": host_username,
            "game_mode": row["game_mode"] or "realtime",
            "time_control": row["time_control"],
            "increment": int(row["increment"] or 0),
            "days_per_move": row["days_per_move"],
            "created_at": row["created_at"],
        })
    return results


def quick_match(
    game_mode: str = "realtime",
    exclude_user_id: Optional[str] = None,
    db_path: Path = None
) -> Optional[dict]:
    """
    Find the oldest public waiting game matching the given mode.

    Args:
        game_mode: 'realtime' or 'correspondence'
        exclude_user_id: User ID to exclude (don't match own games)

    Returns:
        Dict with game info, or None if no match found.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        query = """
            SELECT g.game_id, g.join_code, g.game_mode, g.time_control,
                   g.increment, g.days_per_move, g.created_at,
                   g.player1_user_id, g.player2_user_id,
                   COALESCE(u1.display_name, u1.username) as p1_name,
                   COALESCE(u2.display_name, u2.username) as p2_name,
                   u1.username as p1_username, u2.username as p2_username
            FROM games g
            LEFT JOIN users u1 ON g.player1_user_id = u1.user_id
            LEFT JOIN users u2 ON g.player2_user_id = u2.user_id
            WHERE g.is_public = 1 AND g.online_status = 'waiting'
              AND g.game_mode = ?
              AND g.created_at > ?
        """
        # Exclude stale waiting games (older than 10 minutes)
        stale_cutoff = (datetime.utcnow() - timedelta(minutes=10)).isoformat() + 'Z'
        params: list = [game_mode, stale_cutoff]
        if exclude_user_id:
            query += " AND COALESCE(g.player1_user_id, '') != ? AND COALESCE(g.player2_user_id, '') != ?"
            params.extend([exclude_user_id, exclude_user_id])
        query += " ORDER BY g.created_at ASC LIMIT 1"
        row = conn.execute(query, params).fetchone()

    if not row:
        return None

    host_name = row["p1_name"] or row["p2_name"]
    host_username = row["p1_username"] or row["p2_username"]
    return {
        "game_id": row["game_id"],
        "join_code": row["join_code"],
        "host_display_name": host_name,
        "host_username": host_username,
        "game_mode": row["game_mode"] or "realtime",
        "time_control": row["time_control"],
        "increment": int(row["increment"] or 0),
        "days_per_move": row["days_per_move"],
        "created_at": row["created_at"],
    }


def join_online_game(
    join_code: str,
    guest_user_id: str,
    db_path: Path = None
) -> Optional[dict]:
    """
    Join an existing online game using a join code.

    Args:
        join_code: The 6-character join code
        guest_user_id: User ID of the joining player

    Returns:
        Dict with game_id, guest_color, opponent info, or None if not found/invalid
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    now = datetime.utcnow().isoformat() + 'Z'
    join_code = join_code.upper().strip()

    with get_connection(db_path) as conn:
        # Find the waiting game with this code
        row = conn.execute("""
            SELECT game_id, player1_user_id, player2_user_id, online_status
            FROM games
            WHERE join_code = ?
        """, (join_code,)).fetchone()

        if row is None:
            return None  # Game not found

        if row["online_status"] != "waiting":
            return {"error": "game_not_waiting", "status": row["online_status"]}

        game_id = row["game_id"]
        player1_user_id = row["player1_user_id"]
        player2_user_id = row["player2_user_id"]

        # Determine which slot is for the guest
        if player1_user_id is None:
            # Guest is player 1 (blue)
            guest_color = 0
            host_user_id = player2_user_id
            conn.execute("""
                UPDATE games
                SET player1_user_id = ?, online_status = 'playing', updated_at = ?
                WHERE game_id = ?
            """, (guest_user_id, now, game_id))
        elif player2_user_id is None:
            # Guest is player 2 (red)
            guest_color = 1
            host_user_id = player1_user_id
            conn.execute("""
                UPDATE games
                SET player2_user_id = ?, online_status = 'playing', updated_at = ?
                WHERE game_id = ?
            """, (guest_user_id, now, game_id))
        else:
            # Both slots filled (shouldn't happen for waiting games)
            return {"error": "game_full"}

        conn.commit()

        # Get opponent info
        opponent = None
        if host_user_id:
            if host_user_id.startswith("anon_"):
                # An anon id is the guest's whole credential: never hand it out.
                opponent = {
                    "user_id": None,
                    "display_name": "Anonymous",
                }
            else:
                opponent_row = conn.execute("""
                    SELECT u.user_id, u.username, u.display_name, p.elo_rating
                    FROM users u
                    LEFT JOIN players p ON p.user_id = u.user_id AND p.player_type = 'human'
                    WHERE u.user_id = ?
                """, (host_user_id,)).fetchone()
                if opponent_row:
                    opponent = {
                        "user_id": opponent_row["user_id"],
                        "display_name": opponent_row["display_name"],
                        "username": opponent_row["username"],
                        "elo_rating": opponent_row["elo_rating"] or 1000.0,
                    }

    return {
        "game_id": game_id,
        "your_color": guest_color,
        "opponent": opponent,
        "status": "playing",
    }


def get_game_by_code(
    join_code: str,
    db_path: Path = None
) -> Optional[dict]:
    """
    Look up a game by its join code.

    Returns game data or None if not found.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    join_code = join_code.upper().strip()

    with get_connection(db_path) as conn:
        row = conn.execute("""
            SELECT game_id, player1_user_id, player2_user_id,
                   join_code, online_status, state_json, created_at, updated_at
            FROM games
            WHERE join_code = ?
        """, (join_code,)).fetchone()

        if row is None:
            return None

        return {
            "game_id": row["game_id"],
            "player1_user_id": row["player1_user_id"],
            "player2_user_id": row["player2_user_id"],
            "join_code": row["join_code"],
            "online_status": row["online_status"],
            "state": state_from_json(row["state_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }


def get_online_game_status(
    game_id: str,
    user_id: str,
    db_path: Path = None
) -> Optional[dict]:
    """
    Get the status of an online game from a specific user's perspective.

    Returns dict with game info and user's color, or None if not found/unauthorized.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        row = conn.execute("""
            SELECT g.game_id, g.player1_user_id, g.player2_user_id,
                   g.join_code, g.online_status, g.state_json, g.winner,
                   g.time_control, g.increment,
                   g.game_mode, g.days_per_move, g.move_deadline,
                   u1.display_name as p1_name, u2.display_name as p2_name,
                   u1.username as p1_username, u2.username as p2_username,
                   p1.elo_rating as p1_elo, p2.elo_rating as p2_elo
            FROM games g
            LEFT JOIN users u1 ON g.player1_user_id = u1.user_id
            LEFT JOIN users u2 ON g.player2_user_id = u2.user_id
            LEFT JOIN players p1 ON p1.user_id = g.player1_user_id AND p1.player_type = 'human'
            LEFT JOIN players p2 ON p2.user_id = g.player2_user_id AND p2.player_type = 'human'
            WHERE g.game_id = ?
        """, (game_id,)).fetchone()

        if row is None:
            return None

        # Check if user is part of this game
        if user_id not in (row["player1_user_id"], row["player2_user_id"]):
            return {"error": "not_authorized"}

        your_color = 0 if user_id == row["player1_user_id"] else 1
        state = state_from_json(row["state_json"])
        is_your_turn = state.current_player == your_color

        # Your info
        your_info = None
        if your_color == 0 and row["player1_user_id"]:
            my_id = row["player1_user_id"]
            your_info = {
                "user_id": my_id,
                "display_name": row["p1_name"] or ("Anonymous" if my_id.startswith("anon_") else my_id),
                "username": row["p1_username"],
                **({"elo_rating": row["p1_elo"]} if row["p1_elo"] and not my_id.startswith("anon_") else {}),
            }
        elif your_color == 1 and row["player2_user_id"]:
            my_id = row["player2_user_id"]
            your_info = {
                "user_id": my_id,
                "display_name": row["p2_name"] or ("Anonymous" if my_id.startswith("anon_") else my_id),
                "username": row["p2_username"],
                **({"elo_rating": row["p2_elo"]} if row["p2_elo"] and not my_id.startswith("anon_") else {}),
            }

        # Opponent info
        opponent = None
        if your_color == 0 and row["player2_user_id"]:
            opp_id = row["player2_user_id"]
            opponent = {
                "user_id": None if opp_id.startswith("anon_") else opp_id,
                "display_name": row["p2_name"] or ("Anonymous" if opp_id.startswith("anon_") else opp_id),
                "username": row["p2_username"],
                **({"elo_rating": row["p2_elo"]} if row["p2_elo"] and not opp_id.startswith("anon_") else {}),
            }
        elif your_color == 1 and row["player1_user_id"]:
            opp_id = row["player1_user_id"]
            opponent = {
                "user_id": None if opp_id.startswith("anon_") else opp_id,
                "display_name": row["p1_name"] or ("Anonymous" if opp_id.startswith("anon_") else opp_id),
                "username": row["p1_username"],
                **({"elo_rating": row["p1_elo"]} if row["p1_elo"] and not opp_id.startswith("anon_") else {}),
            }

        # Handle missing columns (old databases)
        tc = row["time_control"] if "time_control" in row.keys() else None
        inc = row["increment"] if "increment" in row.keys() else 0.0
        gm = row["game_mode"] if "game_mode" in row.keys() else "realtime"
        dpm = row["days_per_move"] if "days_per_move" in row.keys() else None
        md = row["move_deadline"] if "move_deadline" in row.keys() else None

        return {
            "game_id": row["game_id"],
            "join_code": row["join_code"],
            "status": row["online_status"],
            "your_color": your_color,
            "your_info": your_info,
            "opponent": opponent,
            "is_your_turn": is_your_turn,
            "winner": row["winner"],
            "state": state,
            "time_control": tc,
            "increment": inc or 0.0,
            "game_mode": gm or "realtime",
            "days_per_move": dpm,
            "move_deadline": md,
        }


def abandon_online_game(
    game_id: str,
    abandoning_user_id: str,
    db_path: Path = None
) -> Optional[dict]:
    """
    Abandon/forfeit an online game.

    The abandoning player loses, opponent wins.

    Returns dict with winner info, or None if not found.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        row = conn.execute("""
            SELECT game_id, player1_user_id, player2_user_id, online_status
            FROM games
            WHERE game_id = ?
        """, (game_id,)).fetchone()

        if row is None:
            return None

        # Check if user is part of this game
        if abandoning_user_id not in (row["player1_user_id"], row["player2_user_id"]):
            return {"error": "not_authorized"}

        # Can only abandon playing or waiting games
        if row["online_status"] not in ("waiting", "playing"):
            return {"error": "cannot_abandon", "status": row["online_status"]}

        # Determine winner (opponent of abandoning player)
        if abandoning_user_id == row["player1_user_id"]:
            winner = 1  # Player 2 wins
        else:
            winner = 0  # Player 1 wins

        # If waiting, just delete the game
        if row["online_status"] == "waiting":
            conn.execute("DELETE FROM games WHERE game_id = ?", (game_id,))
            conn.commit()
            return {"status": "cancelled", "winner": None}

        # Mark as abandoned with winner
        conn.execute("""
            UPDATE games
            SET online_status = 'abandoned', winner = ?, updated_at = ?
            WHERE game_id = ?
        """, (winner, now, game_id))
        conn.commit()

        return {
            "status": "abandoned",
            "winner": winner,
        }


def get_user_online_games(
    user_id: str,
    db_path: Path = None
) -> dict:
    """
    Get all online games for a user, separated by status.

    Returns dict with 'active' (playing) and 'waiting' games.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        rows = conn.execute("""
            SELECT g.game_id, g.player1_user_id, g.player2_user_id,
                   g.join_code, g.online_status, g.state_json, g.winner,
                   g.created_at, g.updated_at,
                   g.game_mode, g.move_deadline,
                   u1.display_name as p1_name, u2.display_name as p2_name,
                   u1.username as p1_username, u2.username as p2_username
            FROM games g
            LEFT JOIN users u1 ON g.player1_user_id = u1.user_id
            LEFT JOIN users u2 ON g.player2_user_id = u2.user_id
            WHERE (g.player1_user_id = ? OR g.player2_user_id = ?)
              AND g.online_status IN ('waiting', 'playing')
            ORDER BY g.updated_at DESC
        """, (user_id, user_id)).fetchall()

        waiting = []
        active = []

        for row in rows:
            your_color = 0 if user_id == row["player1_user_id"] else 1
            state = state_from_json(row["state_json"])

            game_mode = row["game_mode"] if "game_mode" in row.keys() else "realtime"

            game_info = {
                "game_id": row["game_id"],
                "join_code": row["join_code"],
                "status": row["online_status"],
                "your_color": your_color,
                "is_your_turn": state.current_player == your_color,
                "ply": state.ply,
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "game_mode": game_mode or "realtime",
                "move_deadline": row["move_deadline"] if "move_deadline" in row.keys() else None,
            }

            # Add opponent info if present
            if your_color == 0 and row["player2_user_id"]:
                game_info["opponent_name"] = row["p2_name"]
                game_info["opponent_username"] = row["p2_username"]
            elif your_color == 1 and row["player1_user_id"]:
                game_info["opponent_name"] = row["p1_name"]
                game_info["opponent_username"] = row["p1_username"]

            if row["online_status"] == "waiting":
                waiting.append(game_info)
            else:
                active.append(game_info)

        return {
            "waiting": waiting,
            "active": active,
        }


def update_online_game_status(
    game_id: str,
    status: str,
    winner: Optional[int] = None,
    db_path: Path = None
) -> bool:
    """
    Update the online status of a game.

    Returns True if updated successfully.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        if winner is not None:
            cursor = conn.execute("""
                UPDATE games
                SET online_status = ?, winner = ?, updated_at = ?
                WHERE game_id = ?
            """, (status, winner, now, game_id))
        else:
            cursor = conn.execute("""
                UPDATE games
                SET online_status = ?, updated_at = ?
                WHERE game_id = ?
            """, (status, now, game_id))
        conn.commit()
        return cursor.rowcount > 0


def set_move_deadline(game_id: str, deadline: Optional[str], db_path: Path = None) -> bool:
    """Update the move_deadline for a correspondence game.

    Args:
        game_id: The game ID
        deadline: ISO UTC timestamp string, or None to clear

    Returns True if updated successfully.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        cursor = conn.execute("""
            UPDATE games
            SET move_deadline = ?, updated_at = ?
            WHERE game_id = ?
        """, (deadline, now, game_id))
        conn.commit()
        return cursor.rowcount > 0


def get_expired_correspondence_games(db_path: Path = None) -> list[dict]:
    """Get correspondence games where the move deadline has passed.

    Returns list of dicts with game_id, current player info, etc.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        rows = conn.execute("""
            SELECT game_id, player1_user_id, player2_user_id, state_json, move_deadline
            FROM games
            WHERE game_mode = 'correspondence'
              AND online_status = 'playing'
              AND move_deadline IS NOT NULL
              AND move_deadline < ?
        """, (now,)).fetchall()

        results = []
        for row in rows:
            state = state_from_json(row["state_json"])
            results.append({
                "game_id": row["game_id"],
                "player1_user_id": row["player1_user_id"],
                "player2_user_id": row["player2_user_id"],
                "current_player": state.current_player,
                "move_deadline": row["move_deadline"],
            })
        return results


# --- Player Management ---

def generate_ai_player_id(model_version: str, simulations: int) -> str:
    """Generate a consistent player ID for an AI model+sims combo."""
    return f"ai_{model_version}_{simulations}"


def generate_human_player_id(user_id: str) -> str:
    """Generate a player ID for a human user."""
    return f"human_{user_id}"


def create_player(
    player_id: str,
    player_type: str,
    display_name: str,
    user_id: Optional[str] = None,
    model_version: Optional[str] = None,
    simulations: Optional[int] = None,
    elo_rating: float = 1000.0,
    db_path: Path = None
) -> Optional[dict]:
    """
    Create a new player (human or AI).

    Returns player dict on success, None if already exists.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        try:
            conn.execute("""
                INSERT INTO players
                    (player_id, player_type, user_id, model_version, simulations,
                     display_name, elo_rating, elo_games_played, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """, (player_id, player_type, user_id, model_version, simulations,
                  display_name, elo_rating, now))
            conn.commit()
            return {
                "player_id": player_id,
                "player_type": player_type,
                "user_id": user_id,
                "model_version": model_version,
                "simulations": simulations,
                "display_name": display_name,
                "elo_rating": elo_rating,
                "elo_games_played": 0,
                "created_at": now,
            }
        except sqlite3.IntegrityError:
            return None  # Player already exists


def get_player(player_id: str, db_path: Path = None) -> Optional[dict]:
    """Get a player by ID."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        row = conn.execute("""
            SELECT p.*, u.username
            FROM players p
            LEFT JOIN users u ON p.user_id = u.user_id
            WHERE p.player_id = ?
        """, (player_id,)).fetchone()

        if row is None:
            return None

        return {
            "player_id": row["player_id"],
            "player_type": row["player_type"],
            "user_id": row["user_id"],
            "model_version": row["model_version"],
            "simulations": row["simulations"],
            "display_name": row["display_name"],
            "username": row["username"] if "username" in row.keys() else None,
            "elo_rating": row["elo_rating"],
            "elo_games_played": row["elo_games_played"],
            "created_at": row["created_at"],
        }


def get_or_create_ai_player(
    model_version: str,
    simulations: int,
    db_path: Path = None
) -> dict:
    """
    Get or create an AI player for a model+sims combo.

    Always returns a player dict.
    """
    player_id = generate_ai_player_id(model_version, simulations)
    player = get_player(player_id, db_path)

    if player is not None:
        return player

    # Create display name
    display_name = f"{model_version} ({simulations} sims)"

    player = create_player(
        player_id=player_id,
        player_type="ai",
        display_name=display_name,
        model_version=model_version,
        simulations=simulations,
        db_path=db_path,
    )

    # If creation failed (race condition), fetch again
    if player is None:
        player = get_player(player_id, db_path)

    return player


def get_or_create_human_player(
    user_id: str,
    display_name: str,
    db_path: Path = None
) -> dict:
    """
    Get or create a human player for a user.

    Always returns a player dict.
    """
    player_id = generate_human_player_id(user_id)
    player = get_player(player_id, db_path)

    if player is not None:
        return player

    player = create_player(
        player_id=player_id,
        player_type="human",
        display_name=display_name,
        user_id=user_id,
        db_path=db_path,
    )

    # If creation failed (race condition), fetch again
    if player is None:
        player = get_player(player_id, db_path)

    return player


def update_player_elo(
    player_id: str,
    new_rating: float,
    games_increment: int = 1,
    db_path: Path = None
) -> bool:
    """
    Update a player's ELO rating.

    Returns True if updated, False if player not found.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        cursor = conn.execute("""
            UPDATE players
            SET elo_rating = ?,
                elo_games_played = elo_games_played + ?
            WHERE player_id = ?
        """, (new_rating, games_increment, player_id))
        conn.commit()
        return cursor.rowcount > 0


def update_game_result(
    game_id: str,
    winner: Optional[int],
    player1_player_id: Optional[str] = None,
    player2_player_id: Optional[str] = None,
    resigned_by: Optional[int] = None,
    db_path: Path = None
) -> bool:
    """
    Update a game's result and player references.

    Args:
        game_id: The game ID
        winner: 0 for player1 win, 1 for player2 win, None for draw
        player1_player_id: Player ID for player 1
        player2_player_id: Player ID for player 2

    Returns True if updated.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'

    with get_connection(db_path) as conn:
        cursor = conn.execute("""
            UPDATE games
            SET winner = ?,
                player1_player_id = COALESCE(?, player1_player_id),
                player2_player_id = COALESCE(?, player2_player_id),
                resigned_by = COALESCE(?, resigned_by),
                updated_at = ?
            WHERE game_id = ?
        """, (winner, player1_player_id, player2_player_id, resigned_by, now, game_id))
        conn.commit()
        return cursor.rowcount > 0


def get_leaderboard(
    player_type: Optional[str] = None,
    limit: int = 100,
    min_games: int = 0,
    db_path: Path = None
) -> list[dict]:
    """
    Get leaderboard sorted by ELO rating.

    Args:
        player_type: Filter by 'human' or 'ai' (None = all)
        limit: Maximum number of players to return
        min_games: Minimum games played to be included

    Returns:
        List of player dicts sorted by ELO descending.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    conditions = ["elo_games_played >= ?"]
    params = [min_games]

    if player_type:
        conditions.append("player_type = ?")
        params.append(player_type)

    where_clause = " AND ".join(conditions)

    with get_connection(db_path) as conn:
        rows = conn.execute(f"""
            SELECT p.*, u.username
            FROM players p
            LEFT JOIN users u ON p.user_id = u.user_id
            WHERE {where_clause}
            ORDER BY p.elo_rating DESC
            LIMIT ?
        """, params + [limit]).fetchall()

        return [{
            "player_id": row["player_id"],
            "player_type": row["player_type"],
            "user_id": row["user_id"],
            "model_version": row["model_version"],
            "simulations": row["simulations"],
            "display_name": row["display_name"],
            "username": row["username"] if "username" in row.keys() else None,
            "elo_rating": row["elo_rating"],
            "elo_games_played": row["elo_games_played"],
            "created_at": row["created_at"],
        } for row in rows]


def get_player_recent_games(
    player_id: str,
    limit: int = 20,
    db_path: Path = None
) -> list[dict]:
    """
    Get a player's recent games.

    Returns list of game summaries.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    with get_connection(db_path) as conn:
        rows = conn.execute("""
            SELECT g.game_id, g.player1_player_id, g.player2_player_id, g.winner,
                   g.created_at, g.updated_at,
                   p1.display_name as player1_name, p1.elo_rating as player1_elo,
                   p2.display_name as player2_name, p2.elo_rating as player2_elo
            FROM games g
            LEFT JOIN players p1 ON g.player1_player_id = p1.player_id
            LEFT JOIN players p2 ON g.player2_player_id = p2.player_id
            WHERE g.player1_player_id = ? OR g.player2_player_id = ?
            ORDER BY g.updated_at DESC
            LIMIT ?
        """, (player_id, player_id, limit)).fetchall()

        return [{
            "game_id": row["game_id"],
            "player1_player_id": row["player1_player_id"],
            "player2_player_id": row["player2_player_id"],
            "player1_name": row["player1_name"],
            "player2_name": row["player2_name"],
            "player1_elo": row["player1_elo"],
            "player2_elo": row["player2_elo"],
            "winner": row["winner"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        } for row in rows]


def apply_elo_update(
    player1_id: str,
    player2_id: str,
    winner: Optional[int],
    db_path: Path = None
) -> tuple[float, float]:
    """
    Apply ELO rating updates after a game.

    Args:
        player1_id: Player 1's ID
        player2_id: Player 2's ID
        winner: 0 if player1 won, 1 if player2 won, None for draw

    Returns:
        Tuple of (player1_new_rating, player2_new_rating)
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH

    # Import here to avoid circular dependency
    from razzle.training.elo import expected_score, EloRating

    p1 = get_player(player1_id, db_path)
    p2 = get_player(player2_id, db_path)

    if not p1 or not p2:
        raise ValueError("Player not found")

    # Same player = no rating change
    if player1_id == player2_id:
        return p1["elo_rating"], p2["elo_rating"]

    r1 = EloRating(rating=p1["elo_rating"], games_played=p1["elo_games_played"])
    r2 = EloRating(rating=p2["elo_rating"], games_played=p2["elo_games_played"])

    # Determine scores
    if winner == 0:
        score1, score2 = 1.0, 0.0
    elif winner == 1:
        score1, score2 = 0.0, 1.0
    else:
        score1, score2 = 0.5, 0.5

    # Calculate expected scores
    exp1 = expected_score(r1.rating, r2.rating)
    exp2 = expected_score(r2.rating, r1.rating)

    # Update ratings
    new_r1 = r1.rating + r1.k_factor * (score1 - exp1)
    new_r2 = r2.rating + r2.k_factor * (score2 - exp2)

    # Save updates
    update_player_elo(player1_id, new_r1, games_increment=1, db_path=db_path)
    update_player_elo(player2_id, new_r2, games_increment=1, db_path=db_path)

    return new_r1, new_r2


# --- Account game history ---

# A real-time game with no move for this long is shown as abandoned
# (correspondence games can legitimately sit for days).
ABANDONED_AFTER = timedelta(hours=24)


def _is_stale(updated_at: Optional[str], game_mode: Optional[str]) -> bool:
    """True if an unfinished real-time game hasn't been touched in ABANDONED_AFTER."""
    if not updated_at or (game_mode or "realtime") == "correspondence":
        return False
    try:
        last = datetime.fromisoformat(updated_at.rstrip("Z"))
    except ValueError:
        return False
    return datetime.utcnow() - last > ABANDONED_AFTER


def _history_entry(row, user_id: str) -> Optional[dict]:
    """Describe one game row from user_id's perspective (None = skip it)."""
    moves = json.loads(row["moves_json"]) if row["moves_json"] else []
    if not moves:
        return None  # never started
    online_status = row["online_status"] or "local"
    if online_status == "waiting":
        return None

    your_color = 0 if row["player1_user_id"] == user_id else 1
    opp_color = 1 - your_color
    types = (row["player1_type"], row["player2_type"])

    # Final result: explicit winner column, else resignation, else board state
    winner = row["winner"]
    finished = (row["finished_at"] is not None or winner is not None
                or row["resigned_by"] is not None
                or online_status in ("finished", "abandoned"))
    if winner is None and row["resigned_by"] is not None:
        winner = 1 - row["resigned_by"]
    if not finished or winner is None:
        state = state_from_json(row["state_json"])
        if state.is_terminal():
            finished = True
            if winner is None:
                winner = state.get_winner()

    if types[opp_color] == "ai":
        mode = "ai"
        opponent = {
            "type": "ai",
            "name": f"AI Level {row['ai_level']}" if row["ai_level"] else "AI",
            "ai_level": row["ai_level"],
            "ai_model": row["ai_model_version"],
            "ai_simulations": row["ai_simulations"],
        }
    elif online_status != "local":
        mode = "online"
        opp_id = row["player2_user_id"] if your_color == 0 else row["player1_user_id"]
        opp_name = row["p2_name"] if your_color == 0 else row["p1_name"]
        opp_username = row["p2_username"] if your_color == 0 else row["p1_username"]
        if opp_id and opp_id.startswith("anon_"):
            opp_name, opp_username = "Anonymous", None
        opponent = {
            "type": "human",
            "name": opp_name or opp_username or "Opponent",
            "user_id": None if (opp_id or "").startswith("anon_") else opp_id,
            "username": opp_username,
        }
    else:
        mode = "local"  # pass-and-play on one device: no result for "you"
        opponent = {"type": "local", "name": "Pass & play"}

    if online_status == "abandoned" and winner is None:
        result = "aborted"
    elif not finished:
        result = "abandoned" if _is_stale(row["updated_at"], row["game_mode"]) else "in_progress"
    elif mode == "local":
        result = None
    elif winner is None:
        result = "draw"
    else:
        result = "win" if winner == your_color else "loss"

    return {
        "game_id": row["game_id"],
        "mode": mode,
        "game_mode": row["game_mode"] or "realtime",
        "your_color": your_color,
        "opponent": opponent,
        "result": result,
        "winner": winner,
        "resigned": row["resigned_by"] is not None,
        "move_count": len(moves),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "finished_at": row["finished_at"],
    }


def _user_history(user_id: str, db_path: Path = None) -> list[dict]:
    """All of a user's started games, newest first, from their perspective."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        rows = conn.execute("""
            SELECT g.game_id, g.player1_type, g.player2_type,
                   g.player1_user_id, g.player2_user_id, g.state_json, g.moves_json,
                   g.winner, g.resigned_by, g.online_status, g.game_mode,
                   g.ai_model_version, g.ai_simulations, g.ai_level,
                   g.created_at, g.updated_at, g.finished_at,
                   u1.display_name AS p1_name, u1.username AS p1_username,
                   u2.display_name AS p2_name, u2.username AS p2_username
            FROM games g
            LEFT JOIN users u1 ON g.player1_user_id = u1.user_id
            LEFT JOIN users u2 ON g.player2_user_id = u2.user_id
            WHERE g.player1_user_id = ? OR g.player2_user_id = ?
            ORDER BY COALESCE(g.finished_at, g.updated_at) DESC
        """, (user_id, user_id)).fetchall()
    history = []
    for row in rows:
        entry = _history_entry(row, user_id)
        if entry is not None:
            history.append(entry)
    return history


def get_user_game_history(
    user_id: str,
    page: int = 1,
    per_page: int = 20,
    mode: Optional[str] = None,
    db_path: Path = None,
) -> dict:
    """Paginated game history for a user. mode filters to 'ai'/'online'/'local'."""
    page = max(1, page)
    per_page = max(1, min(100, per_page))
    history = _user_history(user_id, db_path)
    if mode:
        history = [g for g in history if g["mode"] == mode]
    total = len(history)
    offset = (page - 1) * per_page
    return {
        "games": history[offset:offset + per_page],
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": (total + per_page - 1) // per_page if total > 0 else 1,
    }


def get_user_ai_progress(user_id: str, db_path: Path = None) -> dict:
    """The user's stored auto-match level and highest AI level beaten."""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM user_ai_progress WHERE user_id = ?", (user_id,)
        ).fetchone()
    if row is None:
        return {"current_level": None, "current_level_updated_at": None,
                "highest_level_beaten": 0}
    return {
        "current_level": row["current_level"],
        "current_level_updated_at": row["current_level_updated_at"],
        "highest_level_beaten": row["highest_level_beaten"] or 0,
    }


def _parse_iso_utc(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp to a naive UTC datetime (None if invalid)."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def update_user_ai_progress(
    user_id: str,
    current_level: Optional[int] = None,
    current_level_updated_at: Optional[str] = None,
    highest_level_beaten: Optional[int] = None,
    db_path: Path = None,
) -> dict:
    """Merge a client's AI progress into the stored record and return the result.

    highest_level_beaten only ever goes up (max of stored and given). The
    current level is last-writer-wins by current_level_updated_at (ISO UTC):
    a device that played more recently wins; a stale device can't roll it back.
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    now = datetime.utcnow().isoformat() + 'Z'
    stored = get_user_ai_progress(user_id, db_path)

    new_level = stored["current_level"]
    new_level_at = stored["current_level_updated_at"]
    if current_level is not None:
        # Normalize to our ISO format; a client clock ahead of ours is clamped
        # to now so it can't pin the level against later changes elsewhere.
        given = _parse_iso_utc(current_level_updated_at) or datetime.utcnow()
        given = min(given, datetime.utcnow())
        stored_at = _parse_iso_utc(new_level_at)
        if new_level is None or stored_at is None or given > stored_at:
            new_level, new_level_at = current_level, given.isoformat() + 'Z'
    new_highest = max(stored["highest_level_beaten"], highest_level_beaten or 0)

    with get_connection(db_path) as conn:
        conn.execute("""
            INSERT INTO user_ai_progress
                (user_id, current_level, current_level_updated_at, highest_level_beaten, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                current_level = excluded.current_level,
                current_level_updated_at = excluded.current_level_updated_at,
                highest_level_beaten = excluded.highest_level_beaten,
                updated_at = excluded.updated_at
        """, (user_id, new_level, new_level_at, new_highest, now))
        conn.commit()
    return {"current_level": new_level, "current_level_updated_at": new_level_at,
            "highest_level_beaten": new_highest}


def get_user_game_summary(user_id: str, db_path: Path = None) -> dict:
    """W/L/D vs AI (overall and by level) and vs humans, plus AI progress."""
    def blank():
        return {"wins": 0, "losses": 0, "draws": 0, "games": 0}

    vs_ai, vs_human, by_level = blank(), blank(), {}
    highest_from_games = 0
    for g in _user_history(user_id, db_path):
        if g["result"] not in ("win", "loss", "draw"):
            continue
        key = {"win": "wins", "loss": "losses", "draw": "draws"}[g["result"]]
        if g["mode"] == "ai":
            buckets = [vs_ai]
            level = g["opponent"].get("ai_level")
            if level:
                buckets.append(by_level.setdefault(level, {"level": level, **blank()}))
                if g["result"] == "win":
                    highest_from_games = max(highest_from_games, level)
        elif g["mode"] == "online":
            buckets = [vs_human]
        else:
            continue
        for b in buckets:
            b[key] += 1
            b["games"] += 1

    progress = get_user_ai_progress(user_id, db_path)
    return {
        "vs_ai": {**vs_ai, "by_level": [by_level[k] for k in sorted(by_level)]},
        "vs_human": vs_human,
        "highest_ai_level_beaten": max(progress["highest_level_beaten"], highest_from_games),
        "auto_match_level": progress["current_level"],
        "auto_match_level_updated_at": progress["current_level_updated_at"],
    }
