"""
FastAPI server for Razzle Dazzle game engine.

Provides REST and WebSocket APIs for game management and AI play.
"""

from __future__ import annotations
import asyncio
import gzip
import logging
import os
import re
import secrets
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Optional
from contextlib import asynccontextmanager

import jwt
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Request, Response, Depends, Cookie, Header, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field, StringConstraints
import shutil

from razzle.core.state import GameState
from razzle.core.moves import (
    get_legal_moves, move_to_algebraic, algebraic_to_move,
    decode_move, encode_move
)
from razzle.core.bitboard import algebraic_to_sq, sq_to_algebraic
from razzle.ai.mcts import MCTS, MCTSConfig, play_move_timed
from razzle.ai.evaluator import BatchedEvaluator, DummyEvaluator
from razzle.ai.network import RazzleNet
from razzle.ai.time_manager import create_time_manager, TimeManager
import random as py_random

from . import persistence

logger = logging.getLogger(__name__)

# --- Opening Book ---
# Book JSON served via GET /opening-book for analysis UI; not used for AI moves.
_BOOK_PATH = Path(__file__).parent.parent / "data" / "opening_book.json"

# --- Bot Types ---
# Available AI bot types:
# - "neural": Uses trained neural network for evaluation (strongest if trained well)
# - "mcts": Pure MCTS with uniform priors over legal moves (good baseline)
# - "random": Picks random legal moves (weakest, useful for testing)
BOT_TYPES = ["neural", "mcts", "random"]
DEFAULT_BOT_TYPE = "neural"  # Use trained neural network model


# --- Pydantic Models ---

class CreateGameRequest(BaseModel):
    player1_type: str = "human"
    player2_type: str = "ai"
    ai_simulations: int = 1024
    bot_type: str = Field(default=DEFAULT_BOT_TYPE, description="AI bot type: 'neural', 'mcts', or 'random'")
    time_control: Optional[float] = Field(default=None, description="Total time per player in seconds. If set, enables dynamic time management.")
    increment: float = Field(default=0.0, description="Time increment per turn in seconds.")
    client_type: Optional[str] = None
    # Optional AI-game metadata for account history (older clients omit these).
    human_color: Optional[int] = Field(default=None, ge=0, le=1, description="Seat the human plays in a human-vs-AI game: 0 = blue (default), 1 = red.")
    ai_level: Optional[int] = Field(default=None, ge=1, le=100, description="Difficulty level of the AI opponent, if known.")
    ai_model: Optional[str] = Field(default=None, max_length=200, description="Model the client-side AI plays with (e.g. 'pegasus_iter_250.pt').")


class CreateGameResponse(BaseModel):
    game_id: str


class BoardState(BaseModel):
    """Board state with bitboards as strings to preserve precision in JavaScript.

    JavaScript's Number type loses precision for integers > 2^53.
    Board uses 56 squares (8x7), so bitboards can exceed this limit.
    """
    p1_pieces: str  # Bitboard as string
    p1_ball: str
    p2_pieces: str
    p2_ball: str


class GameStateResponse(BaseModel):
    game_id: str
    board: BoardState
    current_player: int
    legal_moves: list[int]
    status: str
    winner: Optional[int]
    ply: int
    touched_mask: str  # Bitboard of ineligible receivers (string for JS precision)
    has_passed: bool  # Whether a pass has been made this turn
    last_knight_dst: int = -1  # Destination of opponent's last knight move (-1 if none)
    time_control: Optional[float] = None  # Total time per player in seconds
    increment: float = 0.0  # Time increment per turn in seconds
    time_remaining: Optional[list[float]] = None  # Remaining time [p1, p2] if time controlled
    game_mode: str = "realtime"  # 'realtime' or 'correspondence'
    days_per_move: Optional[float] = None  # Days per move (correspondence only)
    move_deadline: Optional[str] = None  # ISO UTC timestamp when current player's time expires
    moves: list[int] = []  # Full move history


class MakeMoveRequest(BaseModel):
    move: int


class MakeTurnRequest(BaseModel):
    moves: list[int]


class TurnError(Exception):
    def __init__(self, message: str, code: str = "INVALID_TURN"):
        self.message = message
        self.code = code


class AIMoveRequest(BaseModel):
    simulations: int = 800
    temperature: float = 0.0
    bot_type: Optional[str] = Field(default=None, description="AI bot type: 'neural', 'mcts', or 'random'. If None, uses game's default.")
    model: Optional[str] = Field(default=None, description="Model to use: 'random_weights' or path to model file. If None, uses latest model.")
    use_time_control: bool = Field(default=True, description="If game has time control, use dynamic time management for this move.")


class TopMove(BaseModel):
    move: int
    algebraic: str
    visits: int
    value: float


class AIMoveResponse(BaseModel):
    move: int
    algebraic: str
    policy: list[float]
    value: float
    visits: int
    time_ms: int
    top_moves: list[TopMove]
    game_state: GameStateResponse
    difficulty: Optional[float] = Field(default=None, description="Position difficulty [0-1] if using time control")
    remaining_time: Optional[float] = Field(default=None, description="Remaining time in seconds if using time control")


class LegalMove(BaseModel):
    move: int
    algebraic: str
    type: str


class LegalMovesResponse(BaseModel):
    moves: list[LegalMove]


class MoveConversionResponse(BaseModel):
    encoded: Optional[int] = None
    algebraic: Optional[str] = None
    src: int
    dst: int


class HealthResponse(BaseModel):
    status: str
    version: str
    model: Optional[str] = None


# --- Auth Models ---

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32, pattern=r'^[a-zA-Z0-9_]+$')
    password: str = Field(..., min_length=6, max_length=128)
    display_name: Optional[str] = Field(None, max_length=64)


class LoginRequest(BaseModel):
    username: str
    password: str


class UserResponse(BaseModel):
    user_id: str
    username: str
    display_name: Optional[str]
    created_at: str
    last_login_at: Optional[str] = None
    email: Optional[str] = None
    email_verified: bool = False
    auth_provider: str = "local"
    is_admin: bool = False


class AuthResponse(BaseModel):
    user: UserResponse
    message: str
    # Session JWT, returned ONLY to native clients (X-Native-Client: 1) which
    # can't persist the auth cookie. Web clients get None.
    token: Optional[str] = None
    # One-time app-return ticket, set only when completing a native-initiated
    # OAuth flow (the responding page runs in Safari, not the app).
    app_ticket: Optional[str] = None


# --- Email/OAuth Auth Models ---

# Emails, usernames and codes typed on a phone often pick up a stray space
# (QuickType inserts one after a suggestion); strip it before validating.
Trimmed = Annotated[str, StringConstraints(strip_whitespace=True)]


class EmailRegisterRequest(BaseModel):
    email: Trimmed = Field(..., min_length=5, max_length=255)
    username: Trimmed = Field(..., min_length=3, max_length=32, pattern=r'^[a-zA-Z0-9_]+$')
    password: str = Field(..., min_length=6, max_length=128)
    display_name: Optional[str] = Field(None, max_length=64)


class EmailLoginRequest(BaseModel):
    email: Trimmed  # Can be email or username for legacy
    password: str


class GoogleAuthRequest(BaseModel):
    credential: str  # Auth code, ID token, or access token
    redirect_uri: Optional[str] = None  # Required for auth code exchange
    state: Optional[str] = None  # OAuth state; marks native-initiated flows


class GoogleAuthResponse(BaseModel):
    status: str  # 'logged_in' or 'needs_username'
    user: Optional[UserResponse] = None
    temp_token: Optional[str] = None
    email: Optional[str] = None
    suggested_name: Optional[str] = None
    # One-time ticket for native flows: the web callback page (in Safari)
    # deep-links knightball://auth?ticket=... and the app exchanges it for
    # a JWT via /auth/app-ticket/exchange.
    app_ticket: Optional[str] = None


class GoogleCompleteRequest(BaseModel):
    temp_token: str
    username: str = Field(..., min_length=3, max_length=32, pattern=r'^[a-zA-Z0-9_]+$')
    display_name: Optional[str] = Field(None, max_length=64)
    state: Optional[str] = None  # OAuth state; marks native-initiated flows


class AppleAuthRequest(BaseModel):
    identity_token: str  # Apple identity token (RS256 JWT) from the native sheet
    # Apple only supplies the name on FIRST authorization - client forwards it
    display_name: Optional[str] = None


class AppleAuthResponse(BaseModel):
    status: str  # 'logged_in' or 'needs_username'
    user: Optional[UserResponse] = None
    temp_token: Optional[str] = None
    email: Optional[str] = None
    suggested_name: Optional[str] = None
    token: Optional[str] = None  # session JWT (native clients only)


class AppleCompleteRequest(BaseModel):
    temp_token: str
    username: str = Field(..., min_length=3, max_length=32, pattern=r'^[a-zA-Z0-9_]+$')
    display_name: Optional[str] = Field(None, max_length=64)


class MagicLinkRequest(BaseModel):
    email: Trimmed = Field(..., min_length=5, max_length=255)


class MagicLinkVerifyRequest(BaseModel):
    token: str


class MagicCodeVerifyRequest(BaseModel):
    email: Trimmed = Field(..., min_length=5, max_length=255)
    code: Trimmed = Field(..., min_length=6, max_length=6)


class AppTicketExchangeRequest(BaseModel):
    ticket: str
    code_verifier: Optional[str] = None  # PKCE verifier matching the flow's challenge


class AppTicketExchangeResponse(BaseModel):
    token: str
    user: UserResponse


class WsTicketResponse(BaseModel):
    ticket: str


class ForgotPasswordRequest(BaseModel):
    email: Trimmed


class ResetPasswordRequest(BaseModel):
    token: str
    password: str = Field(..., min_length=6, max_length=128)


class VerifyEmailRequest(BaseModel):
    token: str


# --- JWT Configuration ---

JWT_SECRET = os.environ.get("JWT_SECRET", secrets.token_hex(32))
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_HOURS = 24
AUTH_COOKIE_NAME = "knightball_auth"
ANON_COOKIE_NAME = "knightball_anon"

# API key for training/arena worker endpoints (set in docker-compose or env)
TRAINING_API_KEY = os.environ.get("TRAINING_API_KEY", "")

# Allowed origins for CORS (comma-separated, or "*" for dev)
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:7492").split(",")


# --- Rate Limiting ---

from collections import defaultdict

class RateLimiter:
    """Simple in-memory rate limiter by IP address."""
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: dict[str, list[float]] = defaultdict(list)

    def is_allowed(self, key: str) -> bool:
        now = time.time()
        cutoff = now - self.window
        hits = self._hits[key]
        # Prune old entries
        self._hits[key] = [t for t in hits if t > cutoff]
        if len(self._hits[key]) >= self.max_requests:
            return False
        self._hits[key].append(now)
        return True

# 30 requests per minute for logs, 10 per minute for feedback
_logs_limiter = RateLimiter(max_requests=30, window_seconds=60)
_feedback_limiter = RateLimiter(max_requests=10, window_seconds=60)


class TrainingIterationData(BaseModel):
    iteration: int
    timestamp: str
    num_games: int
    p1_wins: int
    p2_wins: int
    draws: int
    avg_game_length: float
    min_game_length: int = 0
    max_game_length: int = 0
    std_game_length: float = 0.0
    training_examples: int
    selfplay_time_sec: float = 0.0
    training_time_sec: float = 0.0
    total_time_sec: float = 0.0
    final_loss: float = 0.0
    final_policy_loss: float = 0.0
    final_value_loss: float = 0.0
    gpu_memory_used_mb: float = 0.0
    gpu_memory_total_mb: float = 0.0
    gpu_utilization_pct: float = 0.0
    cpu_percent: float = 0.0
    device: str = "cpu"
    win_rate_vs_random: Optional[float] = None
    elo_rating: Optional[float] = None


class TrainingStatusResponse(BaseModel):
    status: str  # "no_training", "training", "completed"
    run_id: Optional[str] = None
    start_time: Optional[str] = None
    total_games: int = 0
    total_examples: int = 0
    total_time_sec: float = 0.0
    iterations: list[TrainingIterationData] = []
    config: dict = {}


# --- Training API Models ---

class SubmitGameRequest(BaseModel):
    """Request to submit a training game from a worker."""
    worker_id: str
    moves: list[int]
    result: float  # 1.0 (P0 wins), -1.0 (P1 wins), 0.0 (draw)
    visit_counts: list[dict[str, int]]  # Sparse MCTS visit counts per position
    model_version: Optional[str] = None
    search_values: Optional[list[Optional[float]]] = None  # root search value per move (side to move)


class SubmitGameResponse(BaseModel):
    """Response after submitting a training game."""
    id: int
    status: str = "accepted"


class TrainingGameData(BaseModel):
    """A training game returned to the trainer."""
    id: int
    worker_id: str
    moves: list[int]
    result: float
    visit_counts: list[dict[str, int]]
    model_version: Optional[str]
    created_at: str
    search_values: Optional[list[Optional[float]]] = None


class FetchGamesResponse(BaseModel):
    """Response with pending training games."""
    games: list[TrainingGameData]
    count: int
    total_pending: int


class ModelInfo(BaseModel):
    """Information about a training model."""
    version: str
    iteration: int
    games_trained_on: Optional[int] = None
    final_loss: Optional[float] = None
    final_policy_loss: Optional[float] = None
    final_value_loss: Optional[float] = None
    download_url: str
    created_at: str


class LatestModelResponse(BaseModel):
    """Response with latest model info, or null if none exists."""
    model: Optional[ModelInfo] = None


class UploadModelResponse(BaseModel):
    """Response after uploading a model."""
    version: str
    status: str = "uploaded"


# --- Trainer State Models ---

class TrainerStateInfo(BaseModel):
    """Metadata about a trainer state file."""
    key: str
    iteration: int
    total_games_trained: int
    file_size: int
    download_url: str
    created_at: str


class TrainerStateResponse(BaseModel):
    """Response with trainer state info, or null if none exists."""
    state: Optional[TrainerStateInfo] = None


class UploadTrainerStateResponse(BaseModel):
    """Response after uploading trainer state."""
    key: str
    status: str = "uploaded"


class WorkerStats(BaseModel):
    """Statistics for a single worker."""
    games: int
    last_seen: Optional[str]


class TrainingDashboardResponse(BaseModel):
    """Enhanced training status for dashboard."""
    status: str
    games_pending: int
    games_total: int
    total_games_trained: int = 0
    latest_model: Optional[ModelInfo] = None
    workers: dict[str, WorkerStats]
    models: list[ModelInfo]
    run_name: str = ""          # the current run (the latest upload's version prefix)


class LogEntry(BaseModel):
    timestamp: str
    level: str
    message: str
    data: Optional[Any] = None


class LogRequest(BaseModel):
    entries: list[LogEntry]
    session_id: Optional[str] = None


# --- Training Metrics Models ---

class TrainingMetricsData(BaseModel):
    """Training metrics for a single iteration."""
    id: Optional[int] = None
    iteration: int
    timestamp: Optional[str] = None
    # Policy metrics
    policy_top1_accuracy: Optional[float] = None
    policy_top3_accuracy: Optional[float] = None
    policy_entropy: Optional[float] = None
    policy_legal_mass: Optional[float] = None
    policy_ebf: Optional[float] = None
    policy_confidence: Optional[float] = None
    # Value metrics (validation - computed before training on unseen games)
    value_mean: Optional[float] = None
    value_std: Optional[float] = None
    value_extremity: Optional[float] = None
    value_mse: Optional[float] = None  # True validation MSE
    value_sign_accuracy: Optional[float] = None  # Sign match rate
    value_calibration_error: Optional[float] = None
    # Pass metrics
    pass_decision_rate: Optional[float] = None
    # Loss metrics
    loss_total: Optional[float] = None
    loss_policy: Optional[float] = None
    loss_value: Optional[float] = None
    loss_difficulty: Optional[float] = None
    loss_illegal_penalty: Optional[float] = None
    # Game stats
    num_games: Optional[int] = None
    num_examples: Optional[int] = None
    avg_game_length: Optional[float] = None
    # Meta
    learning_rate: Optional[float] = None
    model_version: Optional[str] = None
    train_time_sec: Optional[float] = None


class SubmitMetricsRequest(BaseModel):
    """Request to submit training metrics."""
    iteration: int
    metrics: dict
    run: Optional[str] = None   # default: from metrics.model_version, else the current run


class SubmitMetricsResponse(BaseModel):
    """Response after submitting metrics."""
    id: int
    status: str = "accepted"


class TrainingMetricsHistoryResponse(BaseModel):
    """Response with training metrics history."""
    metrics: list[TrainingMetricsData]
    total: int
    limit: int
    offset: int


class LatestMetricsResponse(BaseModel):
    """Response with latest training metrics."""
    metrics: Optional[TrainingMetricsData] = None


# --- Player Clock ---

class PlayerClock:
    """Chess-clock style timer for a single player."""

    def __init__(self, total_seconds: float, increment: float = 0.0):
        self.remaining: float = total_seconds
        self.increment: float = increment
        self.turn_start: Optional[float] = None  # time.monotonic() when turn started
        self.first_turn_done: bool = False  # First turn is free (no time deducted)

    def start_turn(self) -> None:
        """Start this player's clock."""
        if self.turn_start is None:
            self.turn_start = time.monotonic()

    def stop_turn(self) -> None:
        """Stop this player's clock, deducting elapsed time and adding increment."""
        if self.turn_start is not None:
            if self.first_turn_done:
                elapsed = time.monotonic() - self.turn_start
                self.remaining = max(0.0, self.remaining - elapsed)
                self.remaining += self.increment
            else:
                # First turn is free — no time deducted, no increment added
                self.first_turn_done = True
            self.turn_start = None

    def get_remaining(self) -> float:
        """Get live remaining time (accounts for currently running clock)."""
        if self.turn_start is not None and self.first_turn_done:
            elapsed = time.monotonic() - self.turn_start
            return max(0.0, self.remaining - elapsed)
        return self.remaining

    def is_expired(self) -> bool:
        """Check if this player's time has run out."""
        return self.get_remaining() <= 0.0


# --- Game Storage ---

class Game:
    """Represents an active game session."""

    def __init__(
        self,
        game_id: str,
        player1_type: str = "human",
        player2_type: str = "ai",
        ai_simulations: int = 1024,
        bot_type: str = DEFAULT_BOT_TYPE,
        time_control: Optional[float] = None,
        increment: float = 0.0,
        online_status: str = "local",
        join_code: Optional[str] = None,
        game_mode: str = "realtime",
        days_per_move: Optional[float] = None,
    ):
        self.game_id = game_id
        self.state = GameState.new_game()
        self.last_activity = time.time()
        self.player_types = [player1_type, player2_type]
        self.ai_simulations = ai_simulations
        self.bot_type = bot_type
        self.time_control = time_control
        self.increment = increment
        self.game_mode = game_mode
        self.days_per_move = days_per_move
        self.move_deadline: Optional[str] = None
        self.websockets: list[WebSocket] = []

        # Player IDs for ELO tracking (set when game starts)
        self.player_ids: list[Optional[str]] = [None, None]
        self.elo_updated: bool = False  # Track if ELO has been updated for this game
        self.result_recorded: bool = False  # Final result written to the DB (history)

        # Resign tracking
        self.resigned_by: Optional[int] = None  # Player who resigned (0 or 1), None if no resignation

        # Online multiplayer state
        self.online_status = online_status  # 'local', 'waiting', 'playing', 'finished', 'abandoned'
        self.join_code = join_code
        self.player_user_ids: list[Optional[str]] = [None, None]  # User IDs for players
        self.player_websockets: dict[str, WebSocket] = {}  # user_id -> WebSocket
        self.player_connected: list[bool] = [False, False]  # Connection status per player
        self.disconnect_timers: dict[str, asyncio.Task] = {}  # user_id -> disconnect grace timer
        self.rematch_pending_from: Optional[str] = None  # user_id of player who requested rematch
        self.abort_timer: Optional[asyncio.Task] = None  # Timer to abort if no first move

        # Create time managers if time control is enabled (for AI time management)
        self.time_managers: list[Optional[TimeManager]] = [None, None]
        if time_control is not None and player2_type == "ai":
            for i in range(2):
                self.time_managers[i] = create_time_manager(
                    total_time=time_control,
                    min_sims=100,
                    max_sims=ai_simulations,
                    default_sims=ai_simulations
                )

        # In-memory move history (kept in sync with persistence)
        self.moves: list[int] = []

        # Player clocks for PvP time controls (both players human, realtime only)
        self.player_clocks: list[Optional[PlayerClock]] = [None, None]
        self.clock_task: Optional[asyncio.Task] = None
        if time_control is not None and player1_type == "human" and player2_type == "human" and game_mode != "correspondence":
            self.player_clocks = [
                PlayerClock(time_control, increment),
                PlayerClock(time_control, increment),
            ]

    def is_correspondence(self) -> bool:
        """Check if this is a correspondence game."""
        return self.game_mode == "correspondence"

    def is_online_game(self) -> bool:
        """Check if this is an online multiplayer game."""
        return self.online_status != "local"

    def get_player_color(self, user_id: str) -> Optional[int]:
        """Get the player color (0 or 1) for a user ID, or None if not a player."""
        if user_id == self.player_user_ids[0]:
            return 0
        elif user_id == self.player_user_ids[1]:
            return 1
        return None

    def can_user_move(self, user_id: str) -> bool:
        """Check if the user is allowed to make a move."""
        if not self.is_online_game():
            return True  # Local games allow any client to move
        player_color = self.get_player_color(user_id)
        if player_color is None:
            return False  # User is not a player
        return player_color == self.state.current_player

    def is_game_over(self) -> bool:
        """Check if the game is over (terminal state or resignation)."""
        return self.state.is_terminal() or self.resigned_by is not None

    def get_winner(self) -> Optional[int]:
        """Get the winner, accounting for resignation."""
        if self.resigned_by is not None:
            return 1 - self.resigned_by  # Opponent wins
        return self.state.get_winner()

    def to_response(self) -> GameStateResponse:
        """Convert to API response."""
        if self.is_game_over():
            status = "finished"
        else:
            status = "playing"

        # Get time remaining if time controlled
        time_remaining = None
        if self.time_control is not None:
            if self.player_clocks[0] is not None:
                # PvP clocks (live countdown)
                time_remaining = [
                    self.player_clocks[0].get_remaining(),
                    self.player_clocks[1].get_remaining(),
                ]
            elif self.time_managers[0] is not None:
                # AI time managers
                time_remaining = [
                    self.time_managers[0].remaining_time,
                    self.time_managers[1].remaining_time,
                ]

        return GameStateResponse(
            game_id=self.game_id,
            board=BoardState(
                p1_pieces=str(self.state.pieces[0]),
                p1_ball=str(self.state.balls[0]),
                p2_pieces=str(self.state.pieces[1]),
                p2_ball=str(self.state.balls[1])
            ),
            current_player=self.state.current_player,
            legal_moves=get_legal_moves(self.state),
            status=status,
            winner=self.get_winner(),
            ply=self.state.ply,
            touched_mask=str(self.state.touched_mask),
            has_passed=self.state.has_passed,
            last_knight_dst=self.state.last_knight_dst,
            time_control=self.time_control,
            increment=self.increment,
            time_remaining=time_remaining,
            game_mode=self.game_mode,
            days_per_move=self.days_per_move,
            move_deadline=self.move_deadline,
            moves=self.moves,
        )

    def record_result(self) -> None:
        """Persist the final result once the game is over (account history).

        Runs on every game-ending path (via check_and_update_elo), independent
        of ELO, which needs both player ids and so skips anonymous games.
        """
        if self.result_recorded or not self.is_game_over():
            return
        try:
            persistence.record_game_finished(
                self.game_id, self.get_winner(), resigned_by=self.resigned_by
            )
            self.result_recorded = True
        except Exception as e:
            logging.error(f"Failed to record result for game {self.game_id}: {e}")

    def check_and_update_elo(self) -> Optional[tuple[float, float]]:
        """
        Check if game is over and update ELO ratings.

        Returns tuple of (p1_new_rating, p2_new_rating) if updated, None otherwise.
        """
        self.record_result()

        if self.elo_updated:
            return None

        if not self.is_game_over():
            return None

        # Need both player IDs to update ELO
        if not self.player_ids[0] or not self.player_ids[1]:
            return None

        winner = self.get_winner()

        try:
            new_r1, new_r2 = persistence.apply_elo_update(
                self.player_ids[0],
                self.player_ids[1],
                winner
            )
            self.elo_updated = True

            # Update game record with winner
            persistence.update_game_result(
                self.game_id,
                winner=winner,
                player1_player_id=self.player_ids[0],
                player2_player_id=self.player_ids[1]
            )

            logging.info(f"Game {self.game_id} ended. Winner: {winner}. "
                        f"ELO: {self.player_ids[0]}={new_r1:.0f}, {self.player_ids[1]}={new_r2:.0f}")
            return (new_r1, new_r2)
        except Exception as e:
            logging.error(f"Failed to update ELO for game {self.game_id}: {e}")
            return None


def setup_game_players(
    game: Game,
    user: Optional[dict],
    model_version: Optional[str]
) -> None:
    """
    Set up player IDs for a game based on player types.

    Args:
        game: The game to set up
        user: Current authenticated user (for human player 1)
        model_version: AI model version being used
    """
    # The signed-in user sits in the human seat: player 1, unless player 1 is
    # the AI (human playing red). In human-vs-human local games the second
    # seat would need a second user, so it stays untracked.
    human_seat = 1 if game.player_types == ["ai", "human"] else 0
    for seat in (0, 1):
        if game.player_types[seat] == "human":
            if user and seat == human_seat:
                player = persistence.get_or_create_human_player(
                    user["user_id"],
                    user.get("display_name") or user.get("username")
                )
                game.player_ids[seat] = player["player_id"]
            # Else: anonymous human, no ELO tracking
        elif game.player_types[seat] == "ai":
            if model_version:
                player = persistence.get_or_create_ai_player(model_version, game.ai_simulations)
                game.player_ids[seat] = player["player_id"]


async def process_turn(game: Game, game_id: str, moves: list[int], user_id: str = None) -> GameStateResponse:
    """
    Process a complete turn atomically.
    Validates all sub-moves, applies them, switches clocks once, and persists.
    Raises TurnError on validation failure (state is rolled back).
    """
    if not moves:
        raise TurnError("No moves provided", "EMPTY_TURN")

    if game.state.is_terminal():
        raise TurnError("Game already finished", "GAME_FINISHED")

    # For online games, check if it's this player's turn
    if game.is_online_game() and user_id:
        if not game.can_user_move(user_id):
            raise TurnError("Not your turn", "NOT_YOUR_TURN")

    # Check player clock before processing
    current = game.state.current_player
    if game.player_clocks[current] and game.player_clocks[current].is_expired():
        raise TurnError("Time expired", "TIME_EXPIRED")

    # Check correspondence deadline
    if game.is_correspondence() and game.move_deadline:
        now_utc = datetime.utcnow().isoformat() + 'Z'
        if now_utc > game.move_deadline:
            raise TurnError("Move deadline expired", "TIME_EXPIRED")

    # Snapshot for rollback
    old_player = game.state.current_player
    state_snapshot = game.state.copy()
    moves_snapshot = list(game.moves)

    applied_moves = []
    try:
        for move in moves:
            legal_moves = get_legal_moves(game.state)
            if move not in legal_moves:
                raise TurnError(f"Invalid move: {move}", "INVALID_MOVE")
            game.state.apply_move(move)
            applied_moves.append(move)
            if game.state.is_terminal():
                break

        # Verify turn completeness: player must have changed OR game must be terminal
        if game.state.current_player == old_player and not game.state.is_terminal():
            raise TurnError("Incomplete turn: player did not change", "INCOMPLETE_TURN")

    except TurnError:
        # Rollback
        game.state = state_snapshot
        game.moves = moves_snapshot
        raise

    # Turn is valid — commit
    game.moves.extend(applied_moves)
    game.last_activity = time.time()

    # Switch clocks once for the whole turn
    new_player = game.state.current_player
    if old_player != new_player and game.player_clocks[old_player]:
        game.player_clocks[old_player].stop_turn()
        if not game.is_game_over() and game.player_clocks[new_player]:
            game.player_clocks[new_player].start_turn()
        persistence.save_time_remaining(game.game_id, [
            game.player_clocks[0].get_remaining() if game.player_clocks[0] else 0.0,
            game.player_clocks[1].get_remaining() if game.player_clocks[1] else 0.0,
        ])

    # Update correspondence deadline on turn change
    if old_player != new_player and game.is_correspondence() and game.days_per_move:
        if not game.is_game_over():
            deadline = (datetime.utcnow() + timedelta(days=game.days_per_move)).isoformat() + 'Z'
            game.move_deadline = deadline
            persistence.set_move_deadline(game.game_id, deadline)
        else:
            game.move_deadline = None
            persistence.set_move_deadline(game.game_id, None)

    # Cancel abort timer on first move
    if game.abort_timer:
        game.abort_timer.cancel()
        game.abort_timer = None

    # Single DB write
    persistence.save_game(game_id, game.state)
    persistence.append_moves(game_id, applied_moves)

    # ELO + online status
    game.check_and_update_elo()
    if game.is_online_game() and game.state.is_terminal():
        game.online_status = "finished"
        persistence.update_online_game_status(game.game_id, "finished", game.state.get_winner())

    # Broadcast
    response = game.to_response()
    await broadcast_state(game, response)

    if game.state.is_terminal():
        winner = game.state.get_winner()
        reason = "ball_reached_goal" if winner is not None else "draw"
        await broadcast_online_event(game, "game_over", {
            "winner": winner,
            "reason": reason
        })

    return response


async def clock_watchdog(game: Game):
    """Background task that checks for clock expiry every 500ms."""
    try:
        while not game.is_game_over():
            await asyncio.sleep(0.5)
            current = game.state.current_player
            clock = game.player_clocks[current]
            if clock and clock.is_expired():
                # Time out - forfeit
                game.resigned_by = current
                if game.is_online_game():
                    game.online_status = "finished"
                    persistence.update_online_game_status(game.game_id, "finished", 1 - current)
                # Persist time remaining
                persistence.save_time_remaining(game.game_id, [
                    game.player_clocks[0].get_remaining() if game.player_clocks[0] else 0.0,
                    game.player_clocks[1].get_remaining() if game.player_clocks[1] else 0.0,
                ])
                game.check_and_update_elo()
                response = game.to_response()
                await broadcast_state(game, response)
                await broadcast_online_event(game, "game_over", {
                    "winner": 1 - current,
                    "reason": "timeout"
                })
                logging.info(f"Game {game.game_id}: Player {current} timed out")
                break
    except asyncio.CancelledError:
        pass
    except Exception as e:
        logging.error(f"Clock watchdog error for game {game.game_id}: {e}")


def start_player_clocks(game: Game):
    """Start player 0's clock and launch the watchdog task."""
    if game.player_clocks[0] is not None:
        game.player_clocks[0].start_turn()
        if game.clock_task is None or game.clock_task.done():
            game.clock_task = asyncio.create_task(clock_watchdog(game))


# Global game storage (in production, use Redis or database)
games: dict[str, Game] = {}

# Global AI evaluator (lazy loaded)
evaluator: Optional[BatchedEvaluator] = None
_model_path_used: Optional[str] = None  # Track which model is loaded
_model_mtime: float = 0  # Track model file modification time

# Directories to search for models (in priority order)
MODEL_SEARCH_DIRS = [
    Path("models"),  # Docker volume mount (/app/models)
    Path("/app/models"),  # Docker container path (absolute)
    Path("output/models"),  # New training pipeline models
    Path("/app/output/models"),  # Docker container path
    Path("/home/projects/razzle/engine/output/new_rules_500"),
    Path("output/new_rules_500"),
    Path("/home/projects/razzle/engine/output/output"),
    Path("output/output"),
    Path("/home/projects/razzle/engine/output"),
    Path("output"),
]


def find_latest_model() -> Optional[tuple[Path, float]]:
    """Find the latest model file by modification time.

    Returns tuple of (path, mtime) or None if no model found.
    """
    latest_model = None
    latest_mtime = 0

    for search_dir in MODEL_SEARCH_DIRS:
        if not search_dir.exists():
            continue
        # Look for model files (iter_*.pt, model_iter_*.pt, or trained_model.pt)
        for pattern in ["iter_*.pt", "*_iter_*.pt", "model_iter_*.pt", "trained_model.pt"]:
            for model_path in search_dir.glob(pattern):
                try:
                    mtime = model_path.stat().st_mtime
                    if mtime > latest_mtime:
                        latest_mtime = mtime
                        latest_model = model_path
                except OSError:
                    continue

    if latest_model:
        return (latest_model, latest_mtime)
    return None


def load_model(model_path: Path) -> Optional[RazzleNet]:
    """Load a model from the given path."""
    try:
        net = RazzleNet.load(model_path, device='cpu')
        logging.info(f"Loaded trained model from {model_path}")
        return net
    except Exception as e:
        logging.warning(f"Failed to load model from {model_path}: {e}")
        return None


def get_evaluator(check_for_updates: bool = False) -> BatchedEvaluator:
    """Get or create the AI evaluator.

    Args:
        check_for_updates: If True, check if a newer model is available and reload if so.
    """
    global evaluator, _model_path_used, _model_mtime

    # Check for newer model if requested
    if check_for_updates and evaluator is not None:
        latest = find_latest_model()
        if latest:
            latest_path, latest_mtime = latest
            if latest_mtime > _model_mtime:
                logging.info(f"Newer model found: {latest_path} (mtime: {latest_mtime} > {_model_mtime})")
                net = load_model(latest_path)
                if net:
                    _model_path_used = str(latest_path)
                    _model_mtime = latest_mtime
                    try:
                        evaluator = BatchedEvaluator(net, device='cpu')
                        logging.info(f"Reloaded evaluator with new model: {latest_path}")
                    except Exception as e:
                        logging.error(f"Failed to create evaluator: {e}")

    # Initial load
    if evaluator is None:
        latest = find_latest_model()
        net = None

        if latest:
            latest_path, latest_mtime = latest
            net = load_model(latest_path)
            if net:
                _model_path_used = str(latest_path)
                _model_mtime = latest_mtime

        if net is None:
            logging.info("No trained model found, using random weights")
            _model_path_used = "random_weights"
            _model_mtime = 0
            net = RazzleNet()

        try:
            evaluator = BatchedEvaluator(net, device='cpu')
        except Exception:
            evaluator = DummyEvaluator()

    return evaluator


def get_model_info() -> str:
    """Get info about which model is loaded."""
    global _model_path_used
    if _model_path_used is None:
        return "not_loaded"
    return _model_path_used


# Cache for per-model evaluators
_model_evaluators: dict[str, BatchedEvaluator] = {}


def get_evaluator_for_model(model_path: Optional[str]) -> BatchedEvaluator:
    """Get an evaluator for a specific model.

    Args:
        model_path: Path to model file, 'random_weights', or None for default (latest).

    Returns:
        BatchedEvaluator for the specified model.
    """
    global _model_evaluators

    # None means use the default (latest) model
    if model_path is None:
        return get_evaluator()

    # Check cache
    if model_path in _model_evaluators:
        return _model_evaluators[model_path]

    # Load the specified model
    if model_path == "random_weights":
        logging.info("Using random weights model")
        net = RazzleNet()
    else:
        path = Path(model_path)
        if not path.exists():
            logging.warning(f"Model not found: {model_path}, using random weights")
            net = RazzleNet()
        else:
            net = load_model(path)
            if net is None:
                logging.warning(f"Failed to load model: {model_path}, using random weights")
                net = RazzleNet()

    try:
        ev = BatchedEvaluator(net, device='cpu')
        _model_evaluators[model_path] = ev
        return ev
    except Exception as e:
        logging.error(f"Failed to create evaluator for {model_path}: {e}")
        return DummyEvaluator()


# --- App Setup ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """App lifespan handler."""
    # Startup: initialize database and load existing games
    persistence.init_db()
    persistence.cleanup_old_games(max_age_days=7)  # Clean up stale games

    # Load persisted games into memory
    # Only unfinished, recently active games: finished games are kept as
    # history and never need to be in memory.
    for game_data in persistence.load_all_games(active_within_days=7):
        game = Game(
            game_id=game_data["game_id"],
            player1_type=game_data["player1_type"],
            player2_type=game_data["player2_type"],
            ai_simulations=game_data["ai_simulations"],
            bot_type=game_data.get("bot_type", DEFAULT_BOT_TYPE),  # Default for old games
            time_control=game_data.get("time_control"),
            increment=game_data.get("increment", 0.0),
            game_mode=game_data.get("game_mode", "realtime"),
            days_per_move=game_data.get("days_per_move"),
        )
        game.state = game_data["state"]
        game.move_deadline = game_data.get("move_deadline")
        games[game.game_id] = game
        logging.info(f"Loaded game {game.game_id} from database")

    logging.info(f"Loaded {len(games)} games from database")

    # Pre-load evaluator
    get_evaluator()

    # Daily SQLite backup
    def _run_backup():
        """Back up the database, keeping the last few.

        The database is 5.6 GB, so 7 uncompressed copies is ~39 GB — enough on its
        own to fill the host (it did). gzip takes a SQLite file down several-fold,
        and the copy is made first so the backup is still a consistent snapshot.
        """
        backup_dir = Path("/app/server/data/backups")
        backup_dir.mkdir(parents=True, exist_ok=True)
        db_path = persistence.DEFAULT_DB_PATH
        if db_path.exists():
            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            backup_path = backup_dir / f"games_{timestamp}.db"
            shutil.copy2(str(db_path), str(backup_path))
            # Compress in place: restore with `gunzip games_<ts>.db.gz`.
            gz_path = backup_path.with_suffix(".db.gz")
            with open(backup_path, "rb") as src, gzip.open(gz_path, "wb", compresslevel=6) as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
            backup_path.unlink()
            logging.info(
                f"Database backed up to {gz_path} "
                f"({gz_path.stat().st_size / 1e9:.2f} GB from {db_path.stat().st_size / 1e9:.2f} GB)"
            )

            # Keep the last 4 (older uncompressed .db backups are swept too)
            backups = sorted(backup_dir.glob("games_*.db*"))
            for old in backups[:-4]:
                old.unlink()
                logging.info(f"Removed old backup {old}")

    # Run backup on startup
    try:
        _run_backup()
    except Exception as e:
        logging.error(f"Startup database backup failed: {e}")

    async def daily_backup():
        """Back up the database every 24 hours."""
        while True:
            await asyncio.sleep(86400)  # 24 hours
            try:
                _run_backup()
            except Exception as e:
                logging.error(f"Database backup failed: {e}")

    backup_task = asyncio.create_task(daily_backup())

    # Start periodic cleanup of stale in-memory games
    async def cleanup_stale_games():
        """Remove finished or abandoned games from memory every 30 minutes.
        Also clean up stale waiting games from DB (older than 10 min)."""
        while True:
            await asyncio.sleep(1800)
            now = time.time()
            stale = [
                gid for gid, g in games.items()
                if (g.state.status != "playing" and now - g.last_activity > 3600)
                or (now - g.last_activity > 86400)  # 24h idle
            ]
            for gid in stale:
                del games[gid]
            if stale:
                logging.info(f"Cleaned up {len(stale)} stale games, {len(games)} active")

            # Clean up stale waiting games from DB
            cleaned = persistence.cleanup_stale_waiting_games(max_age_minutes=10)
            if cleaned > 0:
                logging.info(f"Cleaned up {cleaned} stale waiting games from DB")

    cleanup_task = asyncio.create_task(cleanup_stale_games())

    # Correspondence timeout sweep — forfeit games past their move deadline
    async def correspondence_sweep():
        """Check for expired correspondence games every 60 minutes."""
        while True:
            await asyncio.sleep(3600)  # 60 minutes
            try:
                expired = persistence.get_expired_correspondence_games()
                for eg in expired:
                    game_id = eg["game_id"]
                    current = eg["current_player"]
                    winner = 1 - current  # Opponent of timed-out player wins

                    # Update DB
                    persistence.update_online_game_status(game_id, "finished", winner)
                    persistence.set_move_deadline(game_id, None)

                    # Update in-memory game if present
                    if game_id in games:
                        game = games[game_id]
                        game.resigned_by = current
                        game.online_status = "finished"
                        game.move_deadline = None
                        game.check_and_update_elo()
                        await broadcast_online_event(game, "game_over", {
                            "winner": winner,
                            "reason": "correspondence_timeout"
                        })

                    logging.info(f"Correspondence game {game_id}: Player {current} timed out (deadline passed)")

                if expired:
                    logging.info(f"Correspondence sweep: forfeited {len(expired)} expired games")
            except Exception as e:
                logging.error(f"Correspondence sweep error: {e}")

    sweep_task = asyncio.create_task(correspondence_sweep())

    yield

    backup_task.cancel()
    cleanup_task.cancel()
    sweep_task.cancel()
    games.clear()


app = FastAPI(
    title="KnightBall Engine",
    description="Game engine API for KnightBall",
    version="0.1.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Auth Utilities ---

def create_jwt_token(user_id: str) -> str:
    """Create a JWT token for a user."""
    payload = {
        "sub": user_id,
        "exp": datetime.utcnow() + timedelta(hours=JWT_EXPIRY_HOURS),
        "iat": datetime.utcnow(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_jwt_token(token: str) -> Optional[str]:
    """Decode a JWT token and return the user_id, or None if invalid."""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload.get("sub")
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None


async def get_current_user(
    request: Request,
    auth_cookie: Optional[str] = Cookie(None, alias=AUTH_COOKIE_NAME)
) -> Optional[dict]:
    """Get the current user from the auth cookie or Authorization header.

    The native iOS app can't persist cross-site cookies (WKWebView tracking
    prevention), so it sends the same JWT as `Authorization: Bearer <jwt>`.
    """
    token = auth_cookie
    if not token and request is not None:
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
    if not token:
        return None

    user_id = decode_jwt_token(token)
    if not user_id:
        return None

    user = persistence.get_user_by_id(user_id)
    return user


async def require_auth(
    request: Request,
    auth_cookie: Optional[str] = Cookie(None, alias=AUTH_COOKIE_NAME)
) -> dict:
    """Require authentication, raise 401 if not authenticated."""
    user = await get_current_user(request, auth_cookie)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


async def require_training_key(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
) -> None:
    """Require a valid training API key for worker endpoints."""
    if not TRAINING_API_KEY:
        raise HTTPException(status_code=503, detail="Training API not configured")
    if x_api_key != TRAINING_API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")


async def require_admin_for_ai(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
) -> None:
    """Require admin key for server-side AI (AI now runs client-side)."""
    if not TRAINING_API_KEY or x_api_key != TRAINING_API_KEY:
        raise HTTPException(
            status_code=403,
            detail="Server-side AI is disabled. AI runs in your browser.",
        )


# Client-supplied anon ids (X-Anon-Id header / ?anon_id= WS param) — opaque
# token, same trust level as the anon cookie value.
ANON_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


async def get_user_or_anon(
    request: Request,
    response: Response,
    auth_cookie: Optional[str] = Cookie(None, alias=AUTH_COOKIE_NAME),
    anon_cookie: Optional[str] = Cookie(None, alias=ANON_COOKIE_NAME),
    anon_header: Optional[str] = Header(None, alias="X-Anon-Id"),
) -> dict:
    """Get authenticated user, or create/retrieve anonymous session."""
    # Try real auth first
    user = await get_current_user(request, auth_cookie)
    if user:
        return user

    # Fall back to anonymous session. The native iOS app (capacitor://localhost
    # origin) can't persist cross-site cookies (WKWebView tracking prevention
    # drops them even with SameSite=None), so it sends a client-generated anon
    # id in X-Anon-Id instead.
    anon_id = anon_cookie
    if not anon_id and anon_header and ANON_ID_RE.match(anon_header):
        anon_id = anon_header
    if not anon_id:
        anon_id = secrets.token_hex(16)
        response.set_cookie(
            ANON_COOKIE_NAME, anon_id,
            max_age=86400 * 30,  # 30 days
            httponly=True,
            secure=True,
            samesite="none",  # cross-site: iOS app (capacitor://localhost) must send cookies
        )

    return {
        "user_id": f"anon_{anon_id}",
        "username": "anonymous",
        "display_name": "Anonymous",
        "is_anonymous": True,
    }


# --- Rate Limiting ---

class RateLimiter:
    """Simple in-memory rate limiter by IP address."""

    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: dict[str, list[float]] = {}

    def check(self, key: str) -> bool:
        """Return True if request is allowed, False if rate-limited."""
        now = time.time()
        hits = self._hits.get(key, [])
        # Prune old entries
        hits = [t for t in hits if now - t < self.window]
        if len(hits) >= self.max_requests:
            self._hits[key] = hits
            return False
        hits.append(now)
        self._hits[key] = hits
        return True


auth_limiter = RateLimiter(max_requests=10, window_seconds=60)
game_create_limiter = RateLimiter(max_requests=20, window_seconds=60)


def get_client_ip(request: Request) -> str:
    """Get client IP for rate limiting. Prefer CF-Connecting-IP, which
    Cloudflare sets itself: the first X-Forwarded-For entry is whatever the
    client sent, so rotating it would dodge the limits."""
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip.strip()
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# --- Google / Email Auth Configuration ---

GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "")
RESEND_API_KEY = os.environ.get("RESEND_API_KEY", "")
FRONTEND_URL = os.environ.get("FRONTEND_URL", "https://knightball.org")

resend_limiter = RateLimiter(max_requests=3, window_seconds=3600)  # 3/hour for resend verification


def verify_google_token(credential: str, redirect_uri: Optional[str] = None) -> Optional[dict]:
    """Verify a Google credential. Accepts an auth code, ID token, or access token.
    Returns {sub, email, name} or None."""
    import requests as req_lib

    # Try as an authorization code first (starts with "4/" typically)
    if GOOGLE_CLIENT_SECRET and redirect_uri:
        try:
            resp = req_lib.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "code": credential,
                    "client_id": GOOGLE_CLIENT_ID,
                    "client_secret": GOOGLE_CLIENT_SECRET,
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                },
                timeout=10,
            )
            if resp.status_code == 200:
                tokens = resp.json()
                access_token = tokens.get("access_token")
                if access_token:
                    userinfo = req_lib.get(
                        "https://www.googleapis.com/oauth2/v3/userinfo",
                        headers={"Authorization": f"Bearer {access_token}"},
                        timeout=10,
                    )
                    if userinfo.status_code == 200:
                        info = userinfo.json()
                        return {
                            "sub": info["sub"],
                            "email": info.get("email", ""),
                            "name": info.get("name", ""),
                        }
            else:
                logger.debug(f"Google token exchange failed: {resp.status_code} {resp.text}")
        except Exception as e:
            logger.debug(f"Google auth code exchange failed: {e}")

    # Try as an ID token
    try:
        from google.oauth2 import id_token as google_id_token
        from google.auth.transport import requests as google_requests
        idinfo = google_id_token.verify_oauth2_token(
            credential, google_requests.Request(), GOOGLE_CLIENT_ID
        )
        return {
            "sub": idinfo["sub"],
            "email": idinfo.get("email", ""),
            "name": idinfo.get("name", ""),
        }
    except Exception:
        pass

    # Try as an access token
    try:
        resp = req_lib.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {credential}"},
            timeout=10,
        )
        if resp.status_code == 200:
            info = resp.json()
            return {
                "sub": info["sub"],
                "email": info.get("email", ""),
                "name": info.get("name", ""),
            }
    except Exception as e:
        logger.warning(f"Google token verification failed: {e}")
    return None


async def send_email_via_resend(to: str, subject: str, html: str) -> None:
    """Send an email via Resend API. Fire-and-forget with logging."""
    if not RESEND_API_KEY:
        logger.warning(f"RESEND_API_KEY not set, skipping email to {to}: {subject}")
        return
    try:
        import httpx
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {RESEND_API_KEY}"},
                json={
                    "from": "KnightBall <noreply@send.lazybrains.com>",
                    "to": [to],
                    "subject": subject,
                    "html": html,
                },
                timeout=10.0,
            )
            if resp.status_code >= 400:
                logger.error(f"Resend API error {resp.status_code}: {resp.text}")
    except Exception as e:
        logger.error(f"Failed to send email to {to}: {e}")


APPLE_BUNDLE_ID = os.environ.get("APPLE_BUNDLE_ID", "com.lazybrains.knightball")
_apple_jwks_client = None


def verify_apple_token(identity_token: str) -> Optional[dict]:
    """Verify a Sign in with Apple identity token against Apple's JWKS.

    Returns {sub, email} or None. Requires pyjwt[crypto] (cryptography) for
    RS256 - flag for the container image if missing.
    """
    global _apple_jwks_client
    try:
        if _apple_jwks_client is None:
            _apple_jwks_client = jwt.PyJWKClient("https://appleid.apple.com/auth/keys")
        signing_key = _apple_jwks_client.get_signing_key_from_jwt(identity_token)
        payload = jwt.decode(
            identity_token,
            signing_key.key,
            algorithms=["RS256"],
            audience=APPLE_BUNDLE_ID,
            issuer="https://appleid.apple.com",
        )
        return {"sub": payload["sub"], "email": payload.get("email")}
    except Exception as e:
        logger.warning(f"Apple identity token verification failed: {e}")
        return None


def create_apple_temp_token(apple_id: str, email, name) -> str:
    """Create a short-lived JWT for the Apple username-picker flow."""
    payload = {
        "purpose": "apple_link",
        "apple_id": apple_id,
        "email": email,
        "name": name,
        "exp": datetime.utcnow() + timedelta(minutes=15),
        "iat": datetime.utcnow(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_apple_temp_token(token: str):
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        if payload.get("purpose") != "apple_link":
            return None
        return payload
    except (jwt.ExpiredSignatureError, jwt.InvalidTokenError):
        return None


def create_temp_token(google_id: str, email: str, name: str) -> str:
    """Create a short-lived JWT for the Google username-picker flow."""
    payload = {
        "purpose": "google_link",
        "google_id": google_id,
        "email": email,
        "name": name,
        "exp": datetime.utcnow() + timedelta(minutes=15),
        "iat": datetime.utcnow(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_temp_token(token: str) -> Optional[dict]:
    """Decode a temp token for Google link flow."""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        if payload.get("purpose") != "google_link":
            return None
        return payload
    except (jwt.ExpiredSignatureError, jwt.InvalidTokenError):
        return None


def _set_auth_cookie(response: Response, user_id: str) -> None:
    """Set the JWT auth cookie on a response."""
    token = create_jwt_token(user_id)
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=True,
        samesite="none",  # cross-site: iOS app (capacitor://localhost) must send cookies
        max_age=JWT_EXPIRY_HOURS * 3600,
    )


def _native_token(req: Optional[Request], user_id: str) -> Optional[str]:
    """Return the session JWT in the response body for native clients only.

    The native app can't persist the auth cookie (WKWebView tracking
    prevention), so it stores the JWT and sends it via Authorization header.
    Web clients keep the HttpOnly cookie and never see the token in JS.
    """
    if req is not None and req.headers.get("x-native-client") == "1":
        return create_jwt_token(user_id)
    return None


# --- One-time tickets for the native app (in-memory, single-process server) ---
#
# app tickets:   returned to the native OAuth flow via the web callback page's
#                knightball://auth deep link; exchanged once for a JWT.
# ws tickets:    let an authenticated native client open a WebSocket without
#                putting the long-lived JWT in the URL (access-log exposure) —
#                60s TTL, single use, so a logged value is worthless.
# oauth states:  nonces marking an OAuth round-trip as native-initiated.

_APP_TICKETS: dict = {}  # ticket -> (user_id, expiry_ts)
_WS_TICKETS: dict = {}  # ticket -> (user_id, expiry_ts)
_NATIVE_OAUTH_STATES: dict = {}  # nonce -> (pkce_challenge, expiry_ts)

APP_TICKET_TTL = 300
WS_TICKET_TTL = 60
NATIVE_STATE_TTL = 600


def _prune_tickets(store: dict) -> None:
    now = time.time()
    for key in [k for k, v in store.items() if v[1] < now]:
        store.pop(key, None)


def _mint_ticket(store: dict, user_id: str, ttl: int, challenge: Optional[str] = None) -> str:
    _prune_tickets(store)
    ticket = secrets.token_urlsafe(32)
    store[ticket] = (user_id, time.time() + ttl, challenge)
    return ticket


def _consume_ticket(store: dict, ticket: str, verifier: Optional[str] = None) -> Optional[str]:
    """Return the user_id for a valid ticket and invalidate it, else None.

    If the ticket was minted with a PKCE challenge, the caller must supply the
    matching verifier (SHA-256(verifier) base64url == challenge). This stops
    login-CSRF via crafted knightball://auth?ticket= deep links: a ticket from
    an attacker's flow can't be exchanged by the victim's app, whose verifier
    won't match.
    """
    _prune_tickets(store)
    entry = store.pop(ticket, None)
    if entry is None:
        return None
    user_id, expiry = entry[0], entry[1]
    challenge = entry[2] if len(entry) > 2 else None
    if expiry < time.time():
        return None
    if challenge is not None:
        if not verifier:
            return None
        import hashlib, base64
        computed = base64.urlsafe_b64encode(
            hashlib.sha256(verifier.encode("ascii")).digest()
        ).rstrip(b"=").decode("ascii")
        if computed != challenge:
            return None
    return user_id


def _is_native_oauth_state(state: Optional[str]) -> bool:
    """Check (without consuming) that a state marks a native-initiated OAuth flow."""
    if not state or not state.startswith("native."):
        return False
    _prune_tickets(_NATIVE_OAUTH_STATES)
    nonce = state[len("native."):]
    return nonce in _NATIVE_OAUTH_STATES


# --- Auth Endpoints ---

@app.post("/auth/register", response_model=AuthResponse)
async def register(request: RegisterRequest, response: Response, req: Request = None):
    """Register a new user account (legacy username-only)."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")
    user = persistence.create_user(
        username=request.username,
        password=request.password,
        display_name=request.display_name,
    )

    if not user:
        raise HTTPException(status_code=409, detail="Username already exists")

    _set_auth_cookie(response, user["user_id"])

    return AuthResponse(
        user=UserResponse(**user),
        message="Account created successfully",
        token=_native_token(req, user["user_id"]),
    )


@app.post("/auth/login", response_model=AuthResponse)
async def login(request: LoginRequest, response: Response, req: Request = None):
    """Login with username and password (legacy)."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")
    user = persistence.authenticate_user(
        username=request.username,
        password=request.password,
    )

    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password")

    _set_auth_cookie(response, user["user_id"])

    return AuthResponse(
        user=UserResponse(**user),
        message="Login successful",
        token=_native_token(req, user["user_id"]),
    )


@app.post("/auth/logout")
async def logout(response: Response):
    """Logout by clearing the auth cookie."""
    response.delete_cookie(key=AUTH_COOKIE_NAME)
    return {"message": "Logged out successfully"}


@app.get("/auth/me", response_model=UserResponse)
async def get_me(user: dict = Depends(require_auth)):
    """Get the current authenticated user."""
    return UserResponse(**user)


# --- Email/OAuth Auth Endpoints ---

@app.post("/auth/register/email", response_model=AuthResponse)
async def register_email(request: EmailRegisterRequest, response: Response, req: Request = None):
    """Register with email + username + password."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")

    # Basic email validation
    if "@" not in request.email or "." not in request.email.split("@")[-1]:
        raise HTTPException(status_code=422, detail="Invalid email address")

    user = persistence.create_user_with_email(
        email=request.email,
        username=request.username,
        password=request.password,
        display_name=request.display_name,
    )

    if not user:
        # Check which field conflicted
        if persistence.get_user_by_email(request.email):
            raise HTTPException(status_code=409, detail="Email already registered")
        raise HTTPException(status_code=409, detail="Username already exists")

    _set_auth_cookie(response, user["user_id"])

    # Send verification email (fire-and-forget)
    token = persistence.create_auth_token(user["user_id"], "email_verify", expires_hours=24)
    verify_url = f"{FRONTEND_URL}/verify-email?token={token}"
    await send_email_via_resend(
        to=request.email,
        subject="Verify your KnightBall email",
        html=f'<p>Welcome to KnightBall!</p><p><a href="{verify_url}">Click here to verify your email</a></p><p>This link expires in 24 hours.</p>',
    )

    return AuthResponse(
        user=UserResponse(**user),
        message="Account created. Check your email to verify.",
        token=_native_token(req, user["user_id"]),
    )


@app.post("/auth/login/email", response_model=AuthResponse)
async def login_email(request: EmailLoginRequest, response: Response, req: Request = None):
    """Login with email or username + password."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")

    user = None
    # If input looks like an email, try email auth first
    if "@" in request.email:
        user = persistence.authenticate_user_by_email(request.email, request.password)
    else:
        # Legacy username-based login
        user = persistence.authenticate_user(request.email, request.password)

    if not user:
        raise HTTPException(status_code=401, detail="Invalid email/username or password")

    _set_auth_cookie(response, user["user_id"])

    return AuthResponse(
        user=UserResponse(**user),
        message="Login successful",
        token=_native_token(req, user["user_id"]),
    )


@app.post("/auth/google", response_model=GoogleAuthResponse)
async def google_auth(request: GoogleAuthRequest, response: Response, req: Request = None):
    """Authenticate with Google. Returns logged_in or needs_username."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")

    if not GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=503, detail="Google sign-in not configured")

    google_info = verify_google_token(request.credential, redirect_uri=request.redirect_uri)
    if not google_info:
        raise HTTPException(status_code=401, detail="Invalid Google token")

    google_id = google_info["sub"]
    email = google_info["email"]
    name = google_info["name"]

    # Native-initiated flow: the callback page runs in Safari, so hand back a
    # one-time ticket it can deep-link into the app (knightball://auth).
    def _app_ticket_for(user_id: str):
        if _is_native_oauth_state(request.state):
            entry = _NATIVE_OAUTH_STATES.pop(request.state[len("native."):], None)
            challenge = entry[0] if entry else None
            return _mint_ticket(_APP_TICKETS, user_id, APP_TICKET_TTL, challenge=challenge)
        return None

    # Check if user exists by google_id
    user = persistence.get_user_by_google_id(google_id)
    if user:
        # Existing Google user -> login
        _set_auth_cookie(response, user["user_id"])
        return GoogleAuthResponse(status="logged_in", user=UserResponse(**user),
                                  app_ticket=_app_ticket_for(user["user_id"]))

    # Check if email matches an existing user -> link account
    if email:
        existing = persistence.get_user_by_email(email)
        if existing:
            persistence.link_google_account(existing["user_id"], google_id)
            if not existing.get("email_verified"):
                persistence.set_email_verified(existing["user_id"])
            # Refresh user data
            user = persistence.get_user_by_id(existing["user_id"])
            _set_auth_cookie(response, user["user_id"])
            return GoogleAuthResponse(status="logged_in", user=UserResponse(**user),
                                      app_ticket=_app_ticket_for(user["user_id"]))

    # New user - needs to pick a username
    temp_token = create_temp_token(google_id, email, name)
    return GoogleAuthResponse(
        status="needs_username",
        temp_token=temp_token,
        email=email,
        suggested_name=name,
    )


@app.post("/auth/google/complete", response_model=AuthResponse)
async def google_complete(request: GoogleCompleteRequest, response: Response, req: Request = None):
    """Complete Google sign-up by choosing a username."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")

    payload = decode_temp_token(request.temp_token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    user = persistence.create_user_oauth(
        username=request.username,
        email=payload["email"],
        google_id=payload["google_id"],
        display_name=request.display_name or payload.get("name"),
    )

    if not user:
        # Check which field conflicted
        if persistence.get_user_by_username(request.username):
            raise HTTPException(status_code=409, detail="Username already exists")
        if persistence.get_user_by_email(payload["email"]):
            raise HTTPException(status_code=409, detail="Email already registered")
        if persistence.get_user_by_google_id(payload["google_id"]):
            raise HTTPException(status_code=409, detail="Google account already linked")
        raise HTTPException(status_code=409, detail="Account creation failed")

    _set_auth_cookie(response, user["user_id"])

    app_ticket = None
    if _is_native_oauth_state(request.state):
        entry = _NATIVE_OAUTH_STATES.pop(request.state[len("native."):], None)
        challenge = entry[0] if entry else None
        app_ticket = _mint_ticket(_APP_TICKETS, user["user_id"], APP_TICKET_TTL, challenge=challenge)

    return AuthResponse(
        user=UserResponse(**user),
        message="Account created successfully",
        app_ticket=app_ticket,
    )


@app.get("/auth/google/start")
async def google_auth_start(native: int = 0, code_challenge: Optional[str] = None):
    """Begin the Google OAuth flow server-side.

    The native app opens this URL in the system browser (Google blocks OAuth
    inside embedded webviews, and the webview's capacitor:// origin isn't a
    valid redirect URI anyway). Uses the SAME registered redirect URI as the
    web flow, so no Google Cloud console changes are needed; a `native.` state
    routes the result back into the app via a one-time ticket.
    """
    if not GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=503, detail="Google sign-in not configured")
    state = None
    if native:
        # PKCE: the app supplies SHA-256(verifier); the ticket exchange later
        # requires the verifier, so a leaked/planted ticket is useless.
        if not code_challenge or not re.match(r"^[A-Za-z0-9_-]{40,50}$", code_challenge):
            raise HTTPException(status_code=400, detail="code_challenge required for native flows")
        _prune_tickets(_NATIVE_OAUTH_STATES)
        nonce = secrets.token_urlsafe(16)
        _NATIVE_OAUTH_STATES[nonce] = (code_challenge, time.time() + NATIVE_STATE_TTL)
        state = f"native.{nonce}"
    from urllib.parse import urlencode
    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": f"{FRONTEND_URL}/auth/google/callback",
        "response_type": "code",
        "scope": "openid email profile",
        "access_type": "online",
        "prompt": "select_account",
    }
    if state:
        params["state"] = state
    return RedirectResponse(f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}")


@app.post("/auth/app-ticket/exchange", response_model=AppTicketExchangeResponse)
async def exchange_app_ticket(request: AppTicketExchangeRequest, req: Request = None):
    """Exchange a one-time app ticket (from the native OAuth deep link) for a JWT."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")
    user_id = _consume_ticket(_APP_TICKETS, request.ticket, verifier=request.code_verifier)
    if not user_id:
        raise HTTPException(status_code=401, detail="Invalid or expired ticket")
    user = persistence.get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return AppTicketExchangeResponse(token=create_jwt_token(user_id), user=UserResponse(**user))


@app.post("/auth/apple", response_model=AppleAuthResponse)
async def apple_auth(request: AppleAuthRequest, response: Response, req: Request = None):
    """Sign in with Apple (native app). The sheet is native, so no browser
    round-trip or tickets - the app posts the identity token directly."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")

    info = verify_apple_token(request.identity_token)
    if not info:
        raise HTTPException(status_code=401, detail="Invalid Apple identity token")

    apple_id = info["sub"]
    email = info.get("email")

    user = persistence.get_user_by_apple_id(apple_id)
    if user:
        _set_auth_cookie(response, user["user_id"])
        return AppleAuthResponse(status="logged_in", user=UserResponse(**user),
                                 token=_native_token(req, user["user_id"]))

    # Link by email (Apple emails are verified; private-relay addresses are fine)
    if email:
        existing = persistence.get_user_by_email(email)
        if existing:
            persistence.link_apple_account(existing["user_id"], apple_id)
            if not existing.get("email_verified"):
                persistence.set_email_verified(existing["user_id"])
            user = persistence.get_user_by_id(existing["user_id"])
            _set_auth_cookie(response, user["user_id"])
            return AppleAuthResponse(status="logged_in", user=UserResponse(**user),
                                     token=_native_token(req, user["user_id"]))

    # New user - pick a username in-app
    temp_token = create_apple_temp_token(apple_id, email, request.display_name)
    return AppleAuthResponse(
        status="needs_username",
        temp_token=temp_token,
        email=email,
        suggested_name=request.display_name,
    )


@app.post("/auth/apple/complete", response_model=AuthResponse)
async def apple_complete(request: AppleCompleteRequest, response: Response, req: Request = None):
    """Complete Apple sign-up by choosing a username."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")

    payload = decode_apple_temp_token(request.temp_token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    user = persistence.create_user_apple(
        username=request.username,
        apple_id=payload["apple_id"],
        email=payload.get("email"),
        display_name=request.display_name or payload.get("name"),
    )

    if not user:
        if persistence.get_user_by_username(request.username):
            raise HTTPException(status_code=409, detail="Username already exists")
        if payload.get("email") and persistence.get_user_by_email(payload["email"]):
            raise HTTPException(status_code=409, detail="Email already registered")
        if persistence.get_user_by_apple_id(payload["apple_id"]):
            raise HTTPException(status_code=409, detail="Apple account already linked")
        raise HTTPException(status_code=409, detail="Account creation failed")

    _set_auth_cookie(response, user["user_id"])

    return AuthResponse(
        user=UserResponse(**user),
        message="Account created successfully",
        token=_native_token(req, user["user_id"]),
    )


@app.delete("/auth/account")
async def delete_account(response: Response, user: dict = Depends(require_auth)):
    """Delete the authenticated user's account (App Store guideline 5.1.1(v):
    apps with account creation must offer in-app deletion)."""
    if not persistence.delete_user_account(user["user_id"]):
        raise HTTPException(status_code=404, detail="Account not found")
    response.delete_cookie(key=AUTH_COOKIE_NAME)
    logger.info(f"Account deleted: {user['user_id']}")
    return {"message": "Account deleted"}


@app.post("/auth/ws-ticket", response_model=WsTicketResponse)
async def create_ws_ticket(user: dict = Depends(require_auth)):
    """Mint a one-time, short-lived ticket for authenticating a WebSocket
    handshake (native clients can't send cookies or headers on WS)."""
    return WsTicketResponse(ticket=_mint_ticket(_WS_TICKETS, user["user_id"], WS_TICKET_TTL))


@app.post("/auth/verify-email")
async def verify_email(request: VerifyEmailRequest):
    """Verify email address using token from email link."""
    user_id = persistence.validate_auth_token(request.token, "email_verify")
    if not user_id:
        raise HTTPException(status_code=400, detail="Invalid or expired verification link")

    persistence.set_email_verified(user_id)
    return {"message": "Email verified successfully"}


@app.post("/auth/resend-verification")
async def resend_verification(req: Request, user: dict = Depends(require_auth)):
    """Resend verification email. Rate limited to 3/hour."""
    email = user.get("email")
    if not email:
        raise HTTPException(status_code=400, detail="No email address on account")
    if user.get("email_verified"):
        raise HTTPException(status_code=400, detail="Email already verified")

    if not resend_limiter.check(user["user_id"]):
        raise HTTPException(status_code=429, detail="Too many requests. Try again in an hour.")

    token = persistence.create_auth_token(user["user_id"], "email_verify", expires_hours=24)
    verify_url = f"{FRONTEND_URL}/verify-email?token={token}"
    await send_email_via_resend(
        to=email,
        subject="Verify your KnightBall email",
        html=f'<p>Verify your email for KnightBall:</p><p><a href="{verify_url}">Click here to verify</a></p><p>This link expires in 24 hours.</p>',
    )

    return {"message": "Verification email sent"}


@app.post("/auth/forgot-password")
async def forgot_password(request: ForgotPasswordRequest, req: Request = None):
    """Send password reset email. Always returns success to avoid leaking existence."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")

    user = persistence.get_user_by_email(request.email)
    if user:
        token = persistence.create_auth_token(user["user_id"], "password_reset", expires_hours=1)
        reset_url = f"{FRONTEND_URL}/reset-password?token={token}"
        await send_email_via_resend(
            to=request.email,
            subject="Reset your KnightBall password",
            html=f'<p>Reset your password:</p><p><a href="{reset_url}">Click here to reset your password</a></p><p>This link expires in 1 hour. If you didn\'t request this, ignore this email.</p>',
        )

    # Always return success
    return {"message": "If an account exists with that email, a reset link has been sent."}


@app.post("/auth/reset-password")
async def reset_password(request: ResetPasswordRequest):
    """Reset password using token from email link."""
    user_id = persistence.validate_auth_token(request.token, "password_reset")
    if not user_id:
        raise HTTPException(status_code=400, detail="Invalid or expired reset link")

    persistence.update_password(user_id, request.password)
    return {"message": "Password updated successfully"}


@app.post("/auth/magic-link/request")
async def magic_link_request(request: MagicLinkRequest, req: Request = None):
    """Email a passwordless sign-in link for an existing account. Always
    returns success so the endpoint can't be used to probe which emails
    are registered."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")
    user = persistence.get_user_by_email(request.email)
    if user:
        # Cap link requests per account to limit inbox spam.
        if persistence.count_recent_tokens(user["user_id"], "magic_link", hours=1) < 5:
            token = persistence.create_auth_token(user["user_id"], "magic_link", expires_hours=1)
            # The code is what the app relies on: tapping the link opens Mail's own
            # browser on a fresh install (Universal Links not yet trusted), which
            # signs in that browser, not the app.
            code = persistence.create_auth_code(user["user_id"], "magic_code", expires_minutes=15)
            _magic_code_failures.pop(user["user_id"], None)
            link = f"{FRONTEND_URL}/auth/magic?token={token}"
            await send_email_via_resend(
                to=request.email,
                subject=f"KnightBall sign-in code: {code}",
                html=(
                    f'<p>Your KnightBall sign-in code:</p>'
                    f'<p style="font-size:28px;font-weight:bold;letter-spacing:4px">{code}</p>'
                    f'<p>Type it where you asked to sign in. It expires in 15 minutes.</p>'
                    f'<p>Or <a href="{link}">tap here to sign in</a> on this device (expires in 1 hour).</p>'
                    f'<p>If you didn\'t request this, ignore this email.</p>'
                ),
            )
    return {"message": "If an account exists with that email, a sign-in link has been sent."}


@app.post("/auth/magic-link/verify", response_model=AuthResponse)
async def magic_link_verify(request: MagicLinkVerifyRequest, response: Response, req: Request = None):
    """Consume a magic-link token and start a session (single-use)."""
    user_id = persistence.validate_auth_token(request.token, "magic_link")
    if not user_id:
        raise HTTPException(status_code=400, detail="Invalid or expired sign-in link")
    user = persistence.get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="Account not found")
    _set_auth_cookie(response, user_id)
    return AuthResponse(
        user=UserResponse(**user),
        message="Signed in",
        token=_native_token(req, user_id),
    )


# Wrong-code count per user; at the limit the live code is retired, so a code
# can't be brute-forced (1e6 values, 5 guesses).
_magic_code_failures: dict[str, int] = {}
MAGIC_CODE_MAX_FAILURES = 5


@app.post("/auth/magic-link/verify-code", response_model=AuthResponse)
async def magic_code_verify(request: MagicCodeVerifyRequest, response: Response, req: Request = None):
    """Sign in with the 6-digit code from the sign-in email (single-use)."""
    if req and not auth_limiter.check(get_client_ip(req)):
        raise HTTPException(status_code=429, detail="Too many requests. Try again later.")
    bad = HTTPException(status_code=400, detail="Wrong or expired code")
    user = persistence.get_user_by_email(request.email)
    if not user or not request.code.isdigit():
        raise bad
    user_id = user["user_id"]
    if not persistence.validate_auth_token(f"{user_id}:{request.code}", "magic_code"):
        n = _magic_code_failures.get(user_id, 0) + 1
        if n >= MAGIC_CODE_MAX_FAILURES:
            persistence.retire_auth_codes(user_id, "magic_code")
            _magic_code_failures.pop(user_id, None)
            raise HTTPException(status_code=400, detail="Too many wrong codes. Request a new one.")
        _magic_code_failures[user_id] = n
        raise bad
    _magic_code_failures.pop(user_id, None)
    _set_auth_cookie(response, user_id)
    return AuthResponse(
        user=UserResponse(**user),
        message="Signed in",
        token=_native_token(req, user_id),
    )


# --- REST Endpoints ---

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="ok", version="0.1.0", model=get_model_info())


@app.get("/opening-book")
async def get_opening_book():
    """Serve the opening book JSON for browser inference."""
    if not _BOOK_PATH.exists():
        raise HTTPException(status_code=404, detail="Opening book not generated")
    return FileResponse(
        _BOOK_PATH,
        media_type="application/json",
        headers={"Cache-Control": "public, max-age=3600"},
    )


class AvailableModelInfo(BaseModel):
    """Information about an available model file."""
    name: str  # Display name (filename)
    path: str  # Full path for selection
    mtime: float  # Modification time for sorting
    has_onnx: bool = False  # Whether an ONNX export exists alongside the .pt file


class ModelsResponse(BaseModel):
    """Response for listing available models."""
    models: list[AvailableModelInfo]
    current: str  # Currently loaded model


@app.get("/models", response_model=ModelsResponse)
async def list_models():
    """List all available models."""
    models = []
    seen_paths = set()

    for search_dir in MODEL_SEARCH_DIRS:
        if not search_dir.exists():
            continue
        for pattern in ["iter_*.pt", "*_iter_*.pt", "model_iter_*.pt", "trained_model.pt"]:
            for model_path in search_dir.glob(pattern):
                try:
                    path_str = str(model_path.resolve())
                    if path_str in seen_paths:
                        continue
                    seen_paths.add(path_str)
                    mtime = model_path.stat().st_mtime
                    onnx_path = model_path.with_suffix(".onnx")
                    models.append(AvailableModelInfo(
                        name=model_path.name,
                        path=path_str,
                        mtime=mtime,
                        has_onnx=onnx_path.exists(),
                    ))
                except OSError:
                    continue

    # Sort by modification time (newest first)
    models.sort(key=lambda m: m.mtime, reverse=True)

    # Add "random_weights" as a special option at the beginning
    models.insert(0, AvailableModelInfo(name="random_weights", path="random_weights", mtime=0))

    return ModelsResponse(models=models, current=get_model_info())


# --- On-demand ONNX export ---
_onnx_export_locks: dict[str, threading.Lock] = {}
_onnx_export_locks_lock = threading.Lock()
_onnx_thread_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="onnx-export")


def _get_export_lock(pt_path: str) -> threading.Lock:
    """Get or create a per-model lock for ONNX export."""
    with _onnx_export_locks_lock:
        if pt_path not in _onnx_export_locks:
            _onnx_export_locks[pt_path] = threading.Lock()
        return _onnx_export_locks[pt_path]


def _export_onnx_sync(pt_path: Path, onnx_path: Path) -> None:
    """Export a .pt model to .onnx (runs in thread pool). Uses legacy TorchScript exporter."""
    import torch
    from razzle.core.bitboard import ROWS, COLS

    lock = _get_export_lock(str(pt_path))
    with lock:
        # Double-check after acquiring lock
        if onnx_path.exists():
            return

        logging.info(f"Exporting ONNX: {pt_path} -> {onnx_path}")
        net = RazzleNet.load(pt_path, device="cpu")
        net.eval()
        dummy = torch.randn(1, net.config.num_input_planes, ROWS, COLS)
        torch.onnx.export(
            net,
            dummy,
            str(onnx_path),
            opset_version=17,
            input_names=["board_input"],
            output_names=["policy", "value", "difficulty"],
            dynamic_axes={
                "board_input": {0: "batch"},
                "policy": {0: "batch"},
                "value": {0: "batch"},
                "difficulty": {0: "batch"},
            },
            dynamo=False,  # Use legacy TorchScript exporter (no onnxscript dep)
        )
        size_kb = onnx_path.stat().st_size / 1024
        logging.info(f"ONNX export complete: {onnx_path} ({size_kb:.1f} KB)")


def _find_pt_model(model_name: str) -> Optional[Path]:
    """Find a .pt model file by name across MODEL_SEARCH_DIRS."""
    if not model_name.endswith(".pt"):
        return None
    if "/" in model_name or "\\" in model_name:
        return None
    for search_dir in MODEL_SEARCH_DIRS:
        candidate = search_dir / model_name
        if candidate.exists():
            return candidate
    return None


class OnnxModelInfo(BaseModel):
    """Info about available ONNX model."""
    version: str
    url: str
    size_bytes: int


@app.get("/models/onnx/latest")
async def get_latest_onnx_model():
    """Get info about the latest ONNX model available for browser inference.

    If no ONNX file exists, auto-exports from the latest .pt model.
    """
    # Look for existing ONNX files in model directories
    onnx_files = []
    search_dirs = list(MODEL_SEARCH_DIRS) + [Path("models"), Path(".")]
    for search_dir in search_dirs:
        if not search_dir.exists():
            continue
        for onnx_path in search_dir.glob("*.onnx"):
            try:
                onnx_files.append(onnx_path)
            except OSError:
                continue

    if not onnx_files:
        # No ONNX files exist — try to auto-export from the latest .pt
        latest = find_latest_model()
        if not latest:
            raise HTTPException(status_code=404, detail="No model available")
        pt_path, _ = latest
        onnx_path = pt_path.with_suffix(".onnx")
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(_onnx_thread_pool, _export_onnx_sync, pt_path, onnx_path)
        return OnnxModelInfo(
            version=onnx_path.stem,
            url=f"/models/onnx/{onnx_path.name}",
            size_bytes=onnx_path.stat().st_size,
        )

    # Use highest iteration number (iter_NNN.onnx)
    import re
    def _iter_number(p: Path) -> int:
        m = re.search(r'iter_(\d+)', p.stem)
        return int(m.group(1)) if m else -1
    onnx_files.sort(key=_iter_number, reverse=True)
    best = onnx_files[0]

    return OnnxModelInfo(
        version=best.stem,
        url=f"/models/onnx/{best.name}",
        size_bytes=best.stat().st_size,
    )


@app.get("/models/onnx/by-name/{model_name}")
async def get_onnx_model_by_name(model_name: str):
    """Get or export an ONNX model for a specific .pt file.

    If the ONNX file doesn't exist alongside the .pt, it will be exported on demand.
    Export takes ~2-3 seconds and is protected by per-model locking.
    """
    pt_path = _find_pt_model(model_name)
    if pt_path is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_name}")

    onnx_path = pt_path.with_suffix(".onnx")

    if not onnx_path.exists():
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(_onnx_thread_pool, _export_onnx_sync, pt_path, onnx_path)

    return OnnxModelInfo(
        version=onnx_path.stem,
        url=f"/models/onnx/{onnx_path.name}",
        size_bytes=onnx_path.stat().st_size,
    )


@app.get("/models/onnx/{filename}")
async def download_onnx_model(filename: str):
    """Download an ONNX model file."""
    # Security: only allow .onnx files, no path traversal
    if not filename.endswith(".onnx") or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    search_dirs = list(MODEL_SEARCH_DIRS) + [Path("models"), Path(".")]
    for search_dir in search_dirs:
        candidate = search_dir / filename
        if candidate.exists():
            return FileResponse(
                path=candidate,
                filename=filename,
                media_type="application/octet-stream",
                headers={"Cache-Control": "public, max-age=86400"},
            )

    raise HTTPException(status_code=404, detail="Model file not found")


# Training output directories to check
TRAINING_OUTPUT_DIRS = [
    Path("output/new_rules_500"),  # Latest parallel training with no-draw rules
    Path("/home/projects/razzle/engine/output/new_rules_500"),
    Path("output"),
    Path("output/output"),  # Cloud training extracts here
    Path("output/cloud_run"),
    Path("output_shaped"),
    Path("/home/projects/razzle/engine/output"),
    Path("/home/projects/razzle/engine/output/output"),
    Path("/home/projects/razzle/engine/output/cloud_run"),
]

# Plot directories
PLOTS_DIRS = [
    Path("output/plots"),
    Path("/home/projects/razzle/engine/output/plots"),
]


@app.get("/training/plots/{filename}")
async def get_training_plot(filename: str):
    """Serve training plot images."""
    # Only allow specific filenames for security
    allowed_files = [
        "training_summary.png",
        "loss_curves.png",
        "win_rates.png",
        "game_lengths.png",
        "training_metrics.json",
    ]
    if filename not in allowed_files:
        raise HTTPException(status_code=404, detail="Plot not found")

    for plots_dir in PLOTS_DIRS:
        file_path = plots_dir / filename
        if file_path.exists():
            media_type = "application/json" if filename.endswith(".json") else "image/png"
            return FileResponse(file_path, media_type=media_type)

    raise HTTPException(status_code=404, detail="Plot not found")


@app.get("/training/status", response_model=TrainingStatusResponse)
async def get_training_status():
    """Get current training status and metrics for live dashboard."""
    import json

    # Find the training log
    log_path = None
    for output_dir in TRAINING_OUTPUT_DIRS:
        candidate = output_dir / "training_log.json"
        if candidate.exists():
            log_path = candidate
            break

    if log_path is None:
        return TrainingStatusResponse(status="no_training")

    try:
        with open(log_path, 'r') as f:
            log = json.load(f)
    except (json.JSONDecodeError, IOError):
        return TrainingStatusResponse(status="no_training")

    # Convert iterations to response format
    iterations = []
    for it in log.get('iterations', []):
        iterations.append(TrainingIterationData(
            iteration=it['iteration'],
            timestamp=it.get('timestamp', ''),
            num_games=it['num_games'],
            p1_wins=it['p1_wins'],
            p2_wins=it['p2_wins'],
            draws=it['draws'],
            avg_game_length=it['avg_game_length'],
            min_game_length=it.get('min_game_length', 0),
            max_game_length=it.get('max_game_length', 0),
            std_game_length=it.get('std_game_length', 0.0),
            training_examples=it['training_examples'],
            selfplay_time_sec=it.get('selfplay_time_sec', 0.0),
            training_time_sec=it.get('training_time_sec', 0.0),
            total_time_sec=it.get('total_time_sec', 0.0),
            final_loss=it.get('final_loss', 0.0),
            final_policy_loss=it.get('final_policy_loss', 0.0),
            final_value_loss=it.get('final_value_loss', 0.0),
            gpu_memory_used_mb=it.get('gpu_memory_used_mb', 0.0),
            gpu_memory_total_mb=it.get('gpu_memory_total_mb', 0.0),
            gpu_utilization_pct=it.get('gpu_utilization_pct', 0.0),
            cpu_percent=it.get('cpu_percent', 0.0),
            device=it.get('device', 'cpu'),
            win_rate_vs_random=it.get('win_rate_vs_random'),
            elo_rating=it.get('elo_rating')
        ))

    return TrainingStatusResponse(
        status="training" if iterations else "no_training",
        run_id=log.get('run_id'),
        start_time=log.get('start_time'),
        total_games=log.get('total_games', 0),
        total_examples=log.get('total_examples', 0),
        total_time_sec=log.get('total_time_sec', 0.0),
        iterations=iterations,
        config=log.get('config', {})
    )


# --- Training API Endpoints ---

# Models directory for storing uploaded models
TRAINING_MODELS_DIR = Path(os.environ.get("RAZZLE_MODELS_DIR", "output/models"))
TRAINING_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Trainer state directory for storing optimizer state and replay buffers
TRAINING_STATE_DIR = Path(os.environ.get("RAZZLE_STATE_DIR", "output/trainer_state"))
TRAINING_STATE_DIR.mkdir(parents=True, exist_ok=True)


@app.post("/training/games", response_model=SubmitGameResponse)
async def submit_training_game(request: SubmitGameRequest, _=Depends(require_training_key)):
    """Submit a completed training game from a self-play worker."""
    # Convert visit_counts keys from string to int (JSON doesn't support int keys)
    visit_counts = [
        {int(k): v for k, v in vc.items()}
        for vc in request.visit_counts
    ]

    game_id = persistence.save_training_game(
        worker_id=request.worker_id,
        moves=request.moves,
        result=request.result,
        visit_counts=visit_counts,
        model_version=request.model_version,
        search_values=request.search_values,
    )

    return SubmitGameResponse(id=game_id, status="accepted")


@app.get("/training/games", response_model=FetchGamesResponse)
async def fetch_training_games(
    status: str = "pending",
    limit: int = 100,
    mark_used: bool = True,
    run: Optional[str] = None,
    _=Depends(require_training_key),
):
    """
    Fetch training games for the trainer.

    Args:
        status: Filter by status (default: "pending")
        limit: Maximum number of games to return
        mark_used: If true, atomically mark returned games as "used"
        run: Only games played by this run's models (default: any run)
    """
    if status != "pending":
        raise HTTPException(status_code=400, detail="Only status='pending' is supported")

    games_data, total_pending = persistence.get_pending_training_games(
        limit=limit,
        mark_used=mark_used,
        run=run,
    )

    games = [
        TrainingGameData(
            id=g["id"],
            worker_id=g["worker_id"],
            moves=g["moves"],
            result=g["result"],
            visit_counts=[{str(k): v for k, v in vc.items()} for vc in g["visit_counts"]],
            model_version=g["model_version"],
            created_at=g["created_at"],
            search_values=g.get("search_values"),
        )
        for g in games_data
    ]

    return FetchGamesResponse(
        games=games,
        count=len(games),
        total_pending=total_pending - len(games) if mark_used else total_pending,
    )


@app.get("/training/games/all")
async def get_all_training_games(
    limit: int = 500,
    offset: int = 0,
    _=Depends(require_training_key),
):
    """
    Fetch all training games for analysis (both pending and used).
    Does not mark games as used.
    """
    games, total = persistence.get_all_training_games(limit=limit, offset=offset)
    return {
        "games": games,
        "count": len(games),
        "total": total,
        "offset": offset,
    }


@app.get("/training/models/latest", response_model=LatestModelResponse)
async def get_latest_model(run: Optional[str] = None):
    """Get a run's latest model (default: the current run, i.e. the latest upload's)."""
    model = persistence.get_latest_training_model(run=run)

    if model is None:
        return LatestModelResponse(model=None)

    return LatestModelResponse(
        model=ModelInfo(
            version=model["version"],
            iteration=model["iteration"],
            games_trained_on=model["games_trained_on"],
            final_loss=model["final_loss"],
            final_policy_loss=model["final_policy_loss"],
            final_value_loss=model["final_value_loss"],
            download_url=f"/training/models/{model['version']}/download",
            created_at=model["created_at"],
        )
    )


class ModelsListResponse(BaseModel):
    """Response containing list of available models."""
    models: list[ModelInfo]
    total: int


@app.get("/training/models", response_model=ModelsListResponse)
async def list_training_models_endpoint(limit: int = 100, run: Optional[str] = None):
    """List a run's models (default: every run, newest first)."""
    models = persistence.list_training_models(limit=limit, run=run)
    model_infos = [
        ModelInfo(
            version=m["version"],
            iteration=m["iteration"],
            games_trained_on=m["games_trained_on"],
            final_loss=m["final_loss"],
            final_policy_loss=m["final_policy_loss"],
            final_value_loss=m["final_value_loss"],
            download_url=f"/training/models/{m['version']}/download",
            created_at=m["created_at"],
        )
        for m in models
    ]
    return ModelsListResponse(models=model_infos, total=len(model_infos))


@app.post("/training/models", response_model=UploadModelResponse)
async def upload_training_model(
    version: str = Form(...),
    iteration: int = Form(...),
    games_trained_on: Optional[int] = Form(None),
    final_loss: Optional[float] = Form(None),
    final_policy_loss: Optional[float] = Form(None),
    final_value_loss: Optional[float] = Form(None),
    compressed: Optional[str] = Form(None),
    file: UploadFile = File(...),
    _=Depends(require_training_key),
):
    """Upload a new training model checkpoint."""
    # Validate filename
    is_compressed = compressed == "true" or file.filename.endswith(".gz")
    if not (file.filename.endswith(".pt") or file.filename.endswith(".pt.gz")):
        raise HTTPException(status_code=400, detail="Model file must be a .pt or .pt.gz file")

    # Read the file content
    content = await file.read()

    # Decompress if needed
    if is_compressed:
        try:
            content = gzip.decompress(content)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to decompress: {e}")

    # Save file (always save uncompressed)
    file_path = TRAINING_MODELS_DIR / f"{version}.pt"
    with open(file_path, "wb") as f:
        f.write(content)

    # Save to database
    persistence.save_training_model(
        version=version,
        iteration=iteration,
        file_path=str(file_path),
        games_trained_on=games_trained_on,
        final_loss=final_loss,
        final_policy_loss=final_policy_loss,
        final_value_loss=final_value_loss,
    )

    return UploadModelResponse(version=version, status="uploaded")


@app.get("/training/models/{version}/download")
async def download_training_model(version: str, _=Depends(require_training_key)):
    """Download a specific training model file."""
    model = persistence.get_training_model_by_version(version)

    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")

    file_path = Path(model["file_path"])
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Model file not found on disk")

    return FileResponse(
        path=file_path,
        filename=f"{version}.pt",
        media_type="application/octet-stream",
    )


@app.get("/training/dashboard", response_model=TrainingDashboardResponse)
def get_training_dashboard(  # sync: FastAPI runs it in a thread, so the DB scans never block the event loop
    request: Request,
    auth_cookie: Optional[str] = Cookie(None, alias=AUTH_COOKIE_NAME),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    run: Optional[str] = None,
):
    """Get training status for a run (default: the current run). Public read access."""
    if run is None:
        run = persistence.get_current_training_run()
    stats = persistence.get_training_games_stats()
    models = persistence.list_training_models(limit=10, run=run)
    latest = persistence.get_latest_training_model(run=run)

    # Build worker stats
    workers = {}
    for worker_id, count in stats.get("by_worker", {}).items():
        workers[worker_id] = WorkerStats(
            games=count,
            last_seen=stats.get("worker_last_seen", {}).get(worker_id),
        )

    # Build model info list
    model_infos = [
        ModelInfo(
            version=m["version"],
            iteration=m["iteration"],
            games_trained_on=m["games_trained_on"],
            final_loss=m["final_loss"],
            final_policy_loss=m["final_policy_loss"],
            final_value_loss=m["final_value_loss"],
            download_url=f"/training/models/{m['version']}/download",
            created_at=m["created_at"],
        )
        for m in models
    ]

    latest_model = None
    if latest:
        latest_model = ModelInfo(
            version=latest["version"],
            iteration=latest["iteration"],
            games_trained_on=latest["games_trained_on"],
            final_loss=latest["final_loss"],
            final_policy_loss=latest["final_policy_loss"],
            final_value_loss=latest["final_value_loss"],
            download_url=f"/training/models/{latest['version']}/download",
            created_at=latest["created_at"],
        )

    total_games_trained = persistence.get_total_games_trained(run=run)

    return TrainingDashboardResponse(
        status="active" if workers else "idle",
        games_pending=stats.get("pending", 0),
        games_total=stats.get("total", 0),
        total_games_trained=total_games_trained,
        latest_model=latest_model,
        workers=workers,
        models=model_infos,
        run_name=run,
    )


class ClearTrainingResponse(BaseModel):
    """Response after clearing training data."""
    games_deleted: int
    models_deleted: int
    metrics_deleted: int
    files_deleted: int


@app.delete("/training/clear")
async def clear_training_data(run: Optional[str] = None, _=Depends(require_training_key)):
    """Same as POST /training/reset."""
    result = persistence.clear_training_data(run=run)
    return ClearTrainingResponse(**result)


# --- Training Metrics API Endpoints ---

@app.post("/training/metrics", response_model=SubmitMetricsResponse)
async def submit_training_metrics(request: SubmitMetricsRequest, _=Depends(require_training_key)):
    """
    Submit training metrics from the trainer.

    Stores metrics in the database for historical tracking and dashboard visualization.
    """
    metrics_id = persistence.save_training_metrics(
        iteration=request.iteration,
        metrics=request.metrics,
        run=request.run,
    )
    return SubmitMetricsResponse(id=metrics_id, status="accepted")


@app.get("/training/metrics", response_model=TrainingMetricsHistoryResponse)
async def get_training_metrics(
    limit: int = 100,
    offset: int = 0,
    run: Optional[str] = None,
):
    """
    Get a run's training metrics history (default: the current run).

    Returns metrics for all iterations, ordered by iteration number (ascending).
    """
    metrics, total = persistence.get_training_metrics(limit=limit, offset=offset, run=run)

    return TrainingMetricsHistoryResponse(
        metrics=[TrainingMetricsData(**m) for m in metrics],
        total=total,
        limit=limit,
        offset=offset,
    )


@app.get("/training/metrics/latest", response_model=LatestMetricsResponse)
async def get_latest_training_metrics(run: Optional[str] = None):
    """
    Get a run's most recent training metrics (default: the current run).

    Returns null if no metrics have been recorded yet.
    """
    metrics = persistence.get_latest_training_metrics(run=run)

    if metrics is None:
        return LatestMetricsResponse(metrics=None)

    return LatestMetricsResponse(metrics=TrainingMetricsData(**metrics))


# --- Trainer State Endpoints ---

@app.post("/training/state/{key}", response_model=UploadTrainerStateResponse)
async def upload_trainer_state(
    key: str,
    iteration: int = Form(0),
    total_games_trained: int = Form(0),
    compressed: Optional[str] = Form(None),
    file: UploadFile = File(...),
    _=Depends(require_training_key),
):
    """Upload trainer state (optimizer state, replay buffer, etc.)."""
    content = await file.read()

    # Decompress if needed
    if compressed == "true":
        try:
            content = gzip.decompress(content)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to decompress: {e}")

    # Save file
    file_path = TRAINING_STATE_DIR / f"{key}.dat"
    with open(file_path, "wb") as f:
        f.write(content)

    # Save metadata to DB
    persistence.save_trainer_state_record(
        key=key,
        iteration=iteration,
        total_games_trained=total_games_trained,
        file_path=str(file_path),
        file_size=len(content),
    )

    return UploadTrainerStateResponse(key=key, status="uploaded")


@app.get("/training/state/{key}", response_model=TrainerStateResponse)
async def get_trainer_state(key: str):
    """Get metadata about a trainer state file."""
    record = persistence.get_trainer_state_record(key)

    if record is None:
        return TrainerStateResponse(state=None)

    return TrainerStateResponse(
        state=TrainerStateInfo(
            key=record["key"],
            iteration=record["iteration"],
            total_games_trained=record["total_games_trained"],
            file_size=record["file_size"],
            download_url=f"/training/state/{record['key']}/download",
            created_at=record["created_at"],
        )
    )


@app.get("/training/state/{key}/download")
async def download_trainer_state(key: str):
    """Download a trainer state file."""
    record = persistence.get_trainer_state_record(key)

    if record is None:
        raise HTTPException(status_code=404, detail="Trainer state not found")

    file_path = Path(record["file_path"])
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Trainer state file not found on disk")

    return FileResponse(
        path=file_path,
        filename=f"{key}.dat",
        media_type="application/octet-stream",
    )


class ResetTrainingResponse(BaseModel):
    """Response from training reset."""
    games_deleted: int
    models_deleted: int
    metrics_deleted: int
    trainer_states_deleted: int = 0
    files_deleted: int


@app.post("/training/reset", response_model=ResetTrainingResponse)
async def reset_training(run: Optional[str] = None, _=Depends(require_training_key)):
    """
    Reset training state before a run.

    Without `run`: retires all pending self-play games and the unscoped
    trainer state; every run's model and metric history is kept (a new run
    becomes current when its <run>_iter_000 is uploaded).
    With `run`: restarts that run, removing its model / metric / trainer-state
    records and retiring its pending games.
    Model .pt files and self-play games are never deleted ("games_deleted"
    counts retired pending games).
    """
    result = persistence.clear_training_data(run=run)
    return ResetTrainingResponse(**result)


class TrainingRunInfo(BaseModel):
    run_name: str
    models: int
    latest_iteration: int
    started_at: str
    updated_at: str


class TrainingRunsResponse(BaseModel):
    current: str
    runs: list[TrainingRunInfo]


@app.get("/training/runs", response_model=TrainingRunsResponse)
async def list_training_runs():
    """Every training run with stored models, most recently active first."""
    return TrainingRunsResponse(
        current=persistence.get_current_training_run(),
        runs=[TrainingRunInfo(**r) for r in persistence.list_training_runs()],
    )


# Setup client logging
LOG_DIR = Path("/tmp/knightball-logs")
LOG_DIR.mkdir(exist_ok=True)

# Configure file logger for client logs
client_logger = logging.getLogger("knightball.client")
client_logger.setLevel(logging.DEBUG)
client_log_handler = logging.FileHandler(LOG_DIR / "client.log")
client_log_handler.setFormatter(logging.Formatter("%(message)s"))
client_logger.addHandler(client_log_handler)


@app.post("/logs")
async def receive_logs(request: LogRequest, http_request: Request):
    """Receive logs from the client."""
    client_ip = http_request.client.host if http_request.client else "unknown"
    if not _logs_limiter.is_allowed(client_ip):
        raise HTTPException(status_code=429, detail="Too many requests")
    session_id = request.session_id or "unknown"
    for entry in request.entries:
        log_line = f"[{entry.timestamp}] [{session_id}] [{entry.level.upper()}] {entry.message}"
        if entry.data:
            log_line += f" | {entry.data}"
        client_logger.info(log_line)
    return {"received": len(request.entries)}


class BugReportRequest(BaseModel):
    description: str
    game_id: Optional[str] = None
    game_state: Optional[dict] = None
    moves: Optional[list[int]] = None
    game_mode: Optional[str] = None
    ai_model: Optional[str] = None
    client_info: Optional[str] = None


@app.post("/feedback")
async def submit_bug_report(
    report: BugReportRequest,
    request: Request,
    auth_cookie: Optional[str] = Cookie(None, alias=AUTH_COOKIE_NAME),
):
    """Submit a bug report with optional game context."""
    client_ip = request.client.host if request.client else "unknown"
    if not _feedback_limiter.is_allowed(client_ip):
        raise HTTPException(status_code=429, detail="Too many requests")
    import json as _json
    user = await get_current_user(request, auth_cookie)
    user_id = user["user_id"] if user else None
    report_id = persistence.save_bug_report(
        description=report.description,
        game_id=report.game_id,
        user_id=user_id,
        game_state_json=_json.dumps(report.game_state) if report.game_state else None,
        moves_json=_json.dumps(report.moves) if report.moves else None,
        game_mode=report.game_mode,
        ai_model=report.ai_model,
        client_info=report.client_info,
    )
    return {"id": report_id}


@app.post("/games", response_model=CreateGameResponse)
async def create_game(
    request: CreateGameRequest = None,
    auth_request: Request = None,
    auth_cookie: Optional[str] = Cookie(None, alias=AUTH_COOKIE_NAME)
):
    """Create a new game."""
    if auth_request and not game_create_limiter.check(get_client_ip(auth_request)):
        raise HTTPException(status_code=429, detail="Too many games created. Try again later.")
    if request is None:
        request = CreateGameRequest()

    # Check for newer model on game creation
    get_evaluator(check_for_updates=True)

    # Get current user if authenticated
    user = await get_current_user(auth_request, auth_cookie) if auth_request else None

    # Validate bot type
    bot_type = request.bot_type
    if bot_type not in BOT_TYPES:
        raise HTTPException(status_code=400, detail=f"Invalid bot_type: {bot_type}. Must be one of: {BOT_TYPES}")

    # Human playing red against the AI: the AI takes seat 1 (blue, moves first)
    player1_type, player2_type = request.player1_type, request.player2_type
    if request.human_color == 1 and (player1_type, player2_type) == ("human", "ai"):
        player1_type, player2_type = "ai", "human"
    vs_ai = "ai" in (player1_type, player2_type)

    # The signed-in user takes the human seat
    player1_user_id = player2_user_id = None
    if user:
        if (player1_type, player2_type) == ("ai", "human"):
            player2_user_id = user["user_id"]
        else:
            player1_user_id = user["user_id"]

    game_id = str(uuid.uuid4())[:8]
    game = Game(
        game_id=game_id,
        player1_type=player1_type,
        player2_type=player2_type,
        ai_simulations=request.ai_simulations,
        bot_type=bot_type,
        time_control=request.time_control,
        increment=request.increment,
    )
    games[game_id] = game

    # Get model version for ELO tracking
    # Neural bots use actual model version, others use bot_type as identifier.
    # The AI runs client-side, so a client-reported model is the one actually
    # played; fall back to the server's model for older clients.
    if bot_type == "neural":
        model_version = Path(request.ai_model).name if request.ai_model else get_model_info()
    else:
        model_version = bot_type  # e.g., "mcts", "random"

    # Set up player IDs for ELO tracking
    setup_game_players(game, user, model_version)

    # Persist to database
    persistence.save_game(
        game_id=game_id,
        state=game.state,
        player1_type=player1_type,
        player2_type=player2_type,
        ai_simulations=request.ai_simulations,
        player1_user_id=player1_user_id,
        player2_user_id=player2_user_id,
        ai_model_version=model_version if vs_ai else None,
        bot_type=bot_type,
        client_type=request.client_type,
        ai_level=request.ai_level if vs_ai else None,
    )

    # Update game record with player IDs
    if game.player_ids[0] or game.player_ids[1]:
        persistence.update_game_result(
            game_id,
            winner=None,
            player1_player_id=game.player_ids[0],
            player2_player_id=game.player_ids[1]
        )

    # Start player clocks for local PvP (both players already present)
    if player1_type == "human" and player2_type == "human":
        start_player_clocks(game)

    return CreateGameResponse(game_id=game_id)


@app.get("/games/{game_id}", response_model=GameStateResponse)
async def get_game(game_id: str):
    """Get current game state."""
    if game_id not in games:
        raise HTTPException(status_code=404, detail="Game not found")

    return games[game_id].to_response()


@app.post("/games/{game_id}/move", response_model=GameStateResponse)
async def make_move(
    game_id: str,
    request: MakeMoveRequest,
    auth_request: Request = None,
    auth_cookie: Optional[str] = Cookie(None, alias=AUTH_COOKIE_NAME)
):
    """Make a move in the game."""
    if game_id not in games:
        raise HTTPException(status_code=404, detail="Game not found")

    game = games[game_id]

    if game.state.is_terminal():
        raise HTTPException(status_code=409, detail="Game already finished")

    legal_moves = get_legal_moves(game.state)
    if request.move not in legal_moves:
        logger.warning(
            "INVALID_MOVE (REST) game=%s move=%s legal_moves=%s "
            "current_player=%s has_passed=%s ply=%s "
            "touched_mask=%s balls=%s pieces=%s moves=%s",
            game_id, request.move, legal_moves,
            game.state.current_player, game.state.has_passed, game.state.ply,
            game.state.touched_mask, game.state.balls, game.state.pieces,
            game.moves,
        )
        raise HTTPException(status_code=400, detail="Invalid move")

    # Check player clock before move
    current = game.state.current_player
    if game.player_clocks[current] and game.player_clocks[current].is_expired():
        raise HTTPException(status_code=409, detail="Time expired")

    # Associate user with game if logged in (for users who log in mid-game)
    user = await get_current_user(auth_request, auth_cookie) if auth_request else None
    if user:
        persistence.associate_user_with_game(game_id, user["user_id"])

    old_player = game.state.current_player
    game.state.apply_move(request.move)
    new_player = game.state.current_player
    game.moves.append(request.move)
    game.last_activity = time.time()

    # Switch player clocks if turn changed
    if old_player != new_player and game.player_clocks[old_player]:
        game.player_clocks[old_player].stop_turn()
        if not game.is_game_over() and game.player_clocks[new_player]:
            game.player_clocks[new_player].start_turn()
        # Persist time remaining
        persistence.save_time_remaining(game.game_id, [
            game.player_clocks[0].get_remaining() if game.player_clocks[0] else 0.0,
            game.player_clocks[1].get_remaining() if game.player_clocks[1] else 0.0,
        ])

    # Persist state and record move
    persistence.save_game(game_id, game.state)
    persistence.append_move(game_id, request.move)

    # Check for game over and update ELO
    game.check_and_update_elo()

    # Notify WebSocket clients
    response = game.to_response()
    await broadcast_state(game, response)

    return response


@app.post("/games/{game_id}/turn", response_model=GameStateResponse)
async def make_turn(
    game_id: str,
    request: MakeTurnRequest,
    auth_request: Request = None,
    auth_cookie: Optional[str] = Cookie(None, alias=AUTH_COOKIE_NAME)
):
    """Submit a complete turn (one or more sub-moves) atomically."""
    if game_id not in games:
        raise HTTPException(status_code=404, detail="Game not found")

    game = games[game_id]

    # Associate user with game if logged in
    user = await get_current_user(auth_request, auth_cookie) if auth_request else None
    if user:
        persistence.associate_user_with_game(game_id, user["user_id"])

    try:
        return await process_turn(game, game_id, request.moves, user_id=user["user_id"] if user else None)
    except TurnError as e:
        status = 409 if e.code in ("GAME_FINISHED", "TIME_EXPIRED") else 400
        raise HTTPException(status_code=status, detail=e.message)


@app.post("/games/{game_id}/ai", response_model=AIMoveResponse)
async def get_ai_move(
    game_id: str,
    request: AIMoveRequest = None,
    auth_request: Request = None,
    auth_cookie: Optional[str] = Cookie(None, alias=AUTH_COOKIE_NAME),
    _=Depends(require_admin_for_ai),
):
    """Get AI to calculate and play a move. Requires admin (TRAINING_API_KEY)."""
    if request is None:
        request = AIMoveRequest()

    if game_id not in games:
        raise HTTPException(status_code=404, detail="Game not found")

    game = games[game_id]

    # Use request bot_type if provided, otherwise use game's default
    bot_type = request.bot_type if request.bot_type else game.bot_type
    if bot_type not in BOT_TYPES:
        raise HTTPException(status_code=400, detail=f"Invalid bot_type: {bot_type}. Must be one of: {BOT_TYPES}")

    # Associate user with game if logged in (for users who log in mid-game)
    user = await get_current_user(auth_request, auth_cookie) if auth_request else None
    if user:
        persistence.associate_user_with_game(game_id, user["user_id"])

    if game.state.is_terminal():
        raise HTTPException(status_code=409, detail="Game already finished")

    start_time = time.time()
    difficulty = None
    remaining_time = None

    # Check if we should use time control
    current_player = game.state.current_player
    time_manager = game.time_managers[current_player] if game.time_control else None
    use_time_control = request.use_time_control and time_manager is not None and bot_type == "neural"

    # Handle "random" bot type - just pick a random legal move
    if bot_type == "random":
        legal_moves = get_legal_moves(game.state)
        move = py_random.choice(legal_moves)
        # Create dummy policy and analysis for response
        from razzle.ai.network import NUM_ACTIONS
        policy = [0.0] * NUM_ACTIONS
        if move == -1:
            policy[NUM_ACTIONS - 1] = 1.0  # END_TURN
        else:
            policy[move] = 1.0
        elapsed_ms = int((time.time() - start_time) * 1000)
        top_moves = [TopMove(move=move, algebraic=move_to_algebraic(move), visits=1, value=0.0)]
        total_visits = 1
        value = 0.0
    elif use_time_control:
        # Use dynamic time management based on position difficulty
        ev = get_evaluator_for_model(request.model)

        move, root, info = play_move_timed(
            game.state, ev, time_manager,
            temperature=request.temperature,
            batch_size=16
        )

        policy = MCTS(ev, MCTSConfig(temperature=request.temperature)).get_policy(root).tolist()
        total_visits = info['simulations_done']
        difficulty = info['difficulty']
        remaining_time = time_manager.remaining_time

        elapsed_ms = int(info['elapsed_time'] * 1000)

        # Get analysis
        mcts = MCTS(ev, MCTSConfig(temperature=request.temperature))
        analysis = mcts.analyze(root, top_k=5)
        top_moves = [
            TopMove(
                move=m['move'],
                algebraic=m['algebraic'],
                visits=m['visits'],
                value=m['value']
            )
            for m in analysis
        ]
        value = root.value
    else:
        # Run MCTS with fixed simulations
        if bot_type == "mcts":
            # Pure MCTS with uniform priors over legal moves
            ev = DummyEvaluator()
        else:  # "neural"
            ev = get_evaluator_for_model(request.model)

        # Use temperature for opening diversity (first 2-3 moves = ~6 ply)
        temperature = request.temperature
        if game.state.ply < 6 and temperature == 0.0:
            temperature = 1.0  # Opening diversity

        # Mid-pass positions have narrow trees — use fewer sims
        sims = request.simulations
        if game.state.has_passed:
            sims = max(50, sims // 10)

        config = MCTSConfig(
            num_simulations=sims,
            temperature=temperature,
            batch_size=16 if bot_type == "neural" else 1  # Batching only helps with NN
        )
        mcts = MCTS(ev, config)

        # Run search (batched for neural, regular for mcts)
        if bot_type == "neural":
            root = mcts.search_batched(game.state, add_noise=False)
        else:
            root = mcts.search(game.state, add_noise=False)

        move = mcts.select_move(root)
        policy = mcts.get_policy(root).tolist()
        total_visits = root.visit_count

        elapsed_ms = int((time.time() - start_time) * 1000)

        # Get analysis
        analysis = mcts.analyze(root, top_k=5)
        top_moves = [
            TopMove(
                move=m['move'],
                algebraic=m['algebraic'],
                visits=m['visits'],
                value=m['value']
            )
            for m in analysis
        ]
        value = root.value

    # Apply the move
    game.state.apply_move(move)
    game.moves.append(int(move))

    # Persist state and record move
    persistence.save_game(game_id, game.state)
    persistence.append_move(game_id, move)

    # Check for game over and update ELO
    game.check_and_update_elo()

    # Notify WebSocket clients
    game_response = game.to_response()
    await broadcast_state(game, game_response)

    # Convert numpy types to Python native types for JSON serialization
    return AIMoveResponse(
        move=int(move),
        algebraic=move_to_algebraic(move),
        policy=policy if isinstance(policy, list) else policy.tolist(),
        value=float(value) if value is not None else None,
        visits=int(total_visits),
        time_ms=int(elapsed_ms),
        top_moves=[
            TopMove(
                move=int(tm.move),
                algebraic=tm.algebraic,
                visits=int(tm.visits),
                value=float(tm.value) if tm.value is not None else None
            )
            for tm in top_moves
        ],
        game_state=game_response,
        difficulty=float(difficulty) if difficulty is not None else None,
        remaining_time=float(remaining_time) if remaining_time is not None else None
    )


@app.get("/games/{game_id}/legal-moves", response_model=LegalMovesResponse)
async def get_legal_moves_endpoint(game_id: str):
    """Get all legal moves in human-readable format."""
    if game_id not in games:
        raise HTTPException(status_code=404, detail="Game not found")

    game = games[game_id]
    moves = get_legal_moves(game.state)

    # Determine move types
    ball_sq = None
    for sq in range(56):
        if game.state.balls[game.state.current_player] & (1 << sq):
            ball_sq = sq
            break

    result = []
    for m in moves:
        if m == -1:
            move_type = "end_turn"
        else:
            src, dst = decode_move(m)
            move_type = "pass" if src == ball_sq else "knight"
        result.append(LegalMove(
            move=m,
            algebraic=move_to_algebraic(m),
            type=move_type
        ))

    return LegalMovesResponse(moves=result)


@app.post("/games/{game_id}/undo", response_model=GameStateResponse)
async def undo_move(game_id: str):
    """Undo the last move."""
    if game_id not in games:
        raise HTTPException(status_code=404, detail="Game not found")

    game = games[game_id]

    if not game.state.history:
        raise HTTPException(status_code=400, detail="Nothing to undo")

    # Taking back the final move reopens the game: drop the recorded result
    if game.result_recorded and game.resigned_by is None:
        persistence.clear_game_result(game_id)
        game.result_recorded = False

    game.state.undo_move()
    if game.moves:
        game.moves.pop()

    # Persist state and remove move from history
    persistence.save_game(game_id, game.state)
    persistence.pop_move(game_id)

    response = game.to_response()
    await broadcast_state(game, response)

    return response


class ResignRequest(BaseModel):
    player: Optional[int] = Field(None, description="Player resigning (0 or 1). If not provided, uses current player.")


@app.post("/games/{game_id}/resign", response_model=GameStateResponse)
async def resign_game(
    game_id: str,
    request: ResignRequest = None,
    auth_request: Request = None,
    auth_cookie: Optional[str] = Cookie(None, alias=AUTH_COOKIE_NAME)
):
    """Resign from the game. The opponent wins."""
    if request is None:
        request = ResignRequest()

    if game_id not in games:
        raise HTTPException(status_code=404, detail="Game not found")

    game = games[game_id]

    if game.is_game_over():
        raise HTTPException(status_code=409, detail="Game already finished")

    # Determine which player is resigning
    resigning_player = request.player
    if resigning_player is None:
        # Default to current player (for AI games, this is the human)
        resigning_player = 0  # In AI games, player 0 is human

    if resigning_player not in (0, 1):
        raise HTTPException(status_code=400, detail="Invalid player (must be 0 or 1)")

    # For online games, verify the user is the one resigning
    user = await get_current_user(auth_request, auth_cookie) if auth_request else None
    if game.is_online_game() and user:
        player_color = game.get_player_color(user["user_id"])
        if player_color is not None:
            resigning_player = player_color

    # Mark resignation
    game.resigned_by = resigning_player

    # Stop clocks
    for clock in game.player_clocks:
        if clock:
            clock.stop_turn()
    if game.clock_task and not game.clock_task.done():
        game.clock_task.cancel()

    # Update ELO ratings
    game.check_and_update_elo()

    # Persist the resignation
    persistence.update_game_result(
        game_id,
        winner=game.get_winner(),
        player1_player_id=game.player_ids[0],
        player2_player_id=game.player_ids[1],
        resigned_by=resigning_player,
    )

    response = game.to_response()
    await broadcast_state(game, response)

    return response


# --- Online Multiplayer API Endpoints ---

class CreateOnlineGameRequest(BaseModel):
    host_color: int = Field(0, description="0 for blue (player 1), 1 for red (player 2)")
    time_control: Optional[float] = Field(default=None, description="Total time per player in seconds. None = untimed.")
    increment: float = Field(default=0.0, description="Seconds added per turn after first turn.")
    game_mode: str = Field(default="realtime", description="Game mode: 'realtime' or 'correspondence'")
    days_per_move: Optional[float] = Field(default=None, description="Days per move (correspondence only)")
    is_public: bool = Field(default=False, description="Whether the game appears in the public lobby")
    client_type: Optional[str] = None


class OnlineOpponentInfo(BaseModel):
    user_id: str
    display_name: Optional[str]
    username: Optional[str] = None
    elo_rating: Optional[float] = None


class CreateOnlineGameResponse(BaseModel):
    game_id: str
    join_code: str
    host_color: int
    status: str


class JoinOnlineGameRequest(BaseModel):
    join_code: str = Field(..., min_length=4, max_length=8)


class JoinOnlineGameResponse(BaseModel):
    game_id: str
    your_color: int
    opponent: Optional[OnlineOpponentInfo]
    status: str


class OnlineGameStatusResponse(BaseModel):
    game_id: str
    join_code: str
    status: str
    your_color: int
    your_info: Optional[OnlineOpponentInfo] = None
    opponent: Optional[OnlineOpponentInfo]
    is_your_turn: bool
    winner: Optional[int]
    game_state: GameStateResponse


class LeaveOnlineGameResponse(BaseModel):
    status: str
    winner: Optional[int]


class OnlineGameSummary(BaseModel):
    game_id: str
    join_code: str
    status: str
    your_color: int
    is_your_turn: bool
    ply: int
    opponent_name: Optional[str] = None
    opponent_username: Optional[str] = None
    created_at: str
    updated_at: str
    game_mode: str = "realtime"
    move_deadline: Optional[str] = None


class MyOnlineGamesResponse(BaseModel):
    active: list[OnlineGameSummary]
    waiting: list[OnlineGameSummary]


class PublicGameSummary(BaseModel):
    game_id: str
    join_code: str
    host_display_name: Optional[str]
    host_username: Optional[str] = None
    game_mode: str
    time_control: Optional[float]
    increment: int
    days_per_move: Optional[float]
    created_at: str


class PublicLobbyResponse(BaseModel):
    games: list[PublicGameSummary]


class QuickMatchRequest(BaseModel):
    game_mode: str = Field(default="realtime")
    host_color: int = Field(default=0)
    time_control: Optional[float] = None
    increment: float = 0.0
    days_per_move: Optional[float] = None


class QuickMatchResponse(BaseModel):
    action: str  # 'joined' or 'created'
    game_id: str
    your_color: int
    join_code: Optional[str] = None


@app.post("/games/online", response_model=CreateOnlineGameResponse)
async def create_online_game(
    request: CreateOnlineGameRequest,
    user: dict = Depends(get_user_or_anon)
):
    """
    Create a new online game and get a shareable join code.

    The host chooses their color (0=blue, 1=red).
    Anonymous users are supported.
    """
    if request.host_color not in (0, 1):
        raise HTTPException(status_code=400, detail="host_color must be 0 (blue) or 1 (red)")

    result = persistence.create_online_game(
        host_user_id=user["user_id"],
        host_color=request.host_color,
        time_control=request.time_control,
        increment=request.increment,
        game_mode=request.game_mode,
        days_per_move=request.days_per_move,
        is_public=request.is_public,
        client_type=request.client_type,
    )

    # Also create an in-memory Game object for WebSocket support
    game = Game(
        game_id=result["game_id"],
        player1_type="human",
        player2_type="human",
        ai_simulations=0,
        bot_type="mcts",
        time_control=request.time_control,
        increment=request.increment,
        online_status="waiting",
        join_code=result["join_code"],
        game_mode=request.game_mode,
        days_per_move=request.days_per_move,
    )
    # Set host's user ID in the appropriate slot
    if request.host_color == 0:
        game.player_user_ids[0] = user["user_id"]
    else:
        game.player_user_ids[1] = user["user_id"]

    games[result["game_id"]] = game

    return CreateOnlineGameResponse(**result)


@app.get("/games/online/lobby", response_model=PublicLobbyResponse)
async def get_public_lobby(game_mode: Optional[str] = None):
    """Get public games waiting for opponents."""
    lobby_games = persistence.get_public_lobby_games(game_mode=game_mode)
    return PublicLobbyResponse(
        games=[PublicGameSummary(**g) for g in lobby_games]
    )


@app.post("/games/online/quickmatch", response_model=QuickMatchResponse)
async def quick_match(
    request: QuickMatchRequest,
    user: dict = Depends(get_user_or_anon)
):
    """
    Quick match: join the first available public game, or create a new one.
    """
    # Try to find an existing public game (exclude own games)
    match = persistence.quick_match(game_mode=request.game_mode, exclude_user_id=user["user_id"])

    if match:
        # Join the existing game
        result = persistence.join_online_game(
            join_code=match["join_code"],
            guest_user_id=user["user_id"],
        )
        if result and "error" not in result:
            # Load or create in-memory game object
            game_id = result["game_id"]
            if game_id not in games:
                game_data = persistence.load_game(game_id)
                if game_data:
                    game = Game(
                        game_id=game_id,
                        player1_type="human",
                        player2_type="human",
                        ai_simulations=0,
                        bot_type="mcts",
                        time_control=game_data.get("time_control"),
                        increment=game_data.get("increment", 0.0),
                        online_status="playing",
                        join_code=match["join_code"],
                        game_mode=game_data.get("game_mode", "realtime"),
                        days_per_move=game_data.get("days_per_move"),
                    )
                    game.state = game_data["state"]
                    game.move_deadline = game_data.get("move_deadline")
                    games[game_id] = game

            # Update in-memory game
            if game_id in games:
                g = games[game_id]
                g.online_status = "playing"
                g.player_user_ids[result["your_color"]] = user["user_id"]
                if result.get("opponent"):
                    host_color = 1 - result["your_color"]
                    g.player_user_ids[host_color] = result["opponent"]["user_id"]

                if g.is_correspondence():
                    deadline = (datetime.utcnow() + timedelta(days=g.days_per_move)).isoformat() + 'Z'
                    g.move_deadline = deadline
                    persistence.set_move_deadline(g.game_id, deadline)
                else:
                    start_player_clocks(g)

                # Start abort timer (game aborted if no first move within 30s)
                start_abort_timer(g)

                # Notify host via WebSocket that someone joined
                await broadcast_online_event(g, "player_joined", {
                    "user_id": user["user_id"],
                    "display_name": user.get("display_name") or user.get("username"),
                    "username": user.get("username"),
                    "color": result["your_color"],
                })

            return QuickMatchResponse(
                action="joined",
                game_id=result["game_id"],
                your_color=result["your_color"],
            )

    # No match found - create a new public game
    create_result = persistence.create_online_game(
        host_user_id=user["user_id"],
        host_color=request.host_color,
        time_control=request.time_control,
        increment=request.increment,
        game_mode=request.game_mode,
        days_per_move=request.days_per_move,
        is_public=True,
    )

    # Create in-memory Game object
    game = Game(
        game_id=create_result["game_id"],
        player1_type="human",
        player2_type="human",
        ai_simulations=0,
        bot_type="mcts",
        time_control=request.time_control,
        increment=request.increment,
        online_status="waiting",
        join_code=create_result["join_code"],
        game_mode=request.game_mode,
        days_per_move=request.days_per_move,
    )
    if request.host_color == 0:
        game.player_user_ids[0] = user["user_id"]
    else:
        game.player_user_ids[1] = user["user_id"]

    games[create_result["game_id"]] = game

    return QuickMatchResponse(
        action="created",
        game_id=create_result["game_id"],
        your_color=request.host_color,
        join_code=create_result["join_code"],
    )


@app.post("/games/online/join", response_model=JoinOnlineGameResponse)
async def join_online_game(
    request: JoinOnlineGameRequest,
    user: dict = Depends(get_user_or_anon)
):
    """
    Join an existing online game using a join code.

    Returns game info and opponent details. Anonymous users are supported.
    """
    result = persistence.join_online_game(
        join_code=request.join_code,
        guest_user_id=user["user_id"],
    )

    if result is None:
        raise HTTPException(status_code=404, detail="Game not found")

    if "error" in result:
        if result["error"] == "game_not_waiting":
            raise HTTPException(status_code=409, detail=f"Game is not waiting for players (status: {result.get('status')})")
        elif result["error"] == "game_full":
            raise HTTPException(status_code=409, detail="Game is already full")
        raise HTTPException(status_code=400, detail=result["error"])

    # Load game into memory if not already
    game_id = result["game_id"]
    if game_id not in games:
        game_data = persistence.load_game(game_id)
        if game_data:
            tc = game_data.get("time_control")
            inc = game_data.get("increment", 0.0)
            game = Game(
                game_id=game_id,
                player1_type="human",
                player2_type="human",
                ai_simulations=0,
                bot_type="mcts",
                time_control=tc,
                increment=inc,
                online_status="playing",
                join_code=request.join_code.upper().strip(),
                game_mode=game_data.get("game_mode", "realtime"),
                days_per_move=game_data.get("days_per_move"),
            )
            game.state = game_data["state"]
            game.move_deadline = game_data.get("move_deadline")
            games[game_id] = game

    # Update the in-memory Game object with user IDs
    if game_id in games:
        game = games[game_id]
        game.online_status = "playing"
        # Set guest user ID
        game.player_user_ids[result["your_color"]] = user["user_id"]
        # Set host user ID (opponent)
        if result.get("opponent"):
            host_color = 1 - result["your_color"]
            game.player_user_ids[host_color] = result["opponent"]["user_id"]

        if game.is_correspondence():
            # Set initial move deadline for correspondence games
            deadline = (datetime.utcnow() + timedelta(days=game.days_per_move)).isoformat() + 'Z'
            game.move_deadline = deadline
            persistence.set_move_deadline(game.game_id, deadline)
        else:
            # Start player clocks now that both players are in (realtime only)
            start_player_clocks(game)

        # Start abort timer (game aborted if no first move within 30s)
        start_abort_timer(game)

        # Notify host via WebSocket
        await broadcast_online_event(game, "player_joined", {
            "user_id": user["user_id"],
            "display_name": user.get("display_name") or user.get("username"),
            "color": result["your_color"],
        })

    opponent = None
    if result.get("opponent"):
        opponent = OnlineOpponentInfo(**result["opponent"])

    return JoinOnlineGameResponse(
        game_id=result["game_id"],
        your_color=result["your_color"],
        opponent=opponent,
        status=result["status"],
    )


@app.get("/games/online/mine", response_model=MyOnlineGamesResponse)
async def get_my_online_games(
    user: dict = Depends(get_user_or_anon)
):
    """
    List all online games for the current user.

    Returns active (playing) and waiting games separately.
    """
    result = persistence.get_user_online_games(user["user_id"])

    return MyOnlineGamesResponse(
        active=[OnlineGameSummary(**g) for g in result["active"]],
        waiting=[OnlineGameSummary(**g) for g in result["waiting"]],
    )


# NOTE: must be registered AFTER /games/online/mine — Starlette matches routes in
# registration order, so this dynamic route would otherwise shadow the static one.
@app.get("/games/online/{game_id}", response_model=OnlineGameStatusResponse)
async def get_online_game_status(
    game_id: str,
    user: dict = Depends(get_user_or_anon)
):
    """
    Get the current status of an online game.

    User must be a participant in the game.
    """
    result = persistence.get_online_game_status(game_id, user["user_id"])

    if result is None:
        raise HTTPException(status_code=404, detail="Game not found")

    if "error" in result:
        if result["error"] == "not_authorized":
            raise HTTPException(status_code=403, detail="You are not a participant in this game")
        raise HTTPException(status_code=400, detail=result["error"])

    # Build game state response
    state = result["state"]

    # Load into memory if needed
    if game_id not in games:
        tc = result.get("time_control")
        inc = result.get("increment", 0.0)
        game = Game(
            game_id=game_id,
            player1_type="human",
            player2_type="human",
            ai_simulations=0,
            bot_type="mcts",
            time_control=tc,
            increment=inc,
            game_mode=result.get("game_mode", "realtime"),
            days_per_move=result.get("days_per_move"),
        )
        game.state = state
        game.move_deadline = result.get("move_deadline")
        games[game_id] = game
    else:
        game = games[game_id]

    opponent = None
    if result.get("opponent"):
        opponent = OnlineOpponentInfo(**result["opponent"])

    your_info = None
    if result.get("your_info"):
        your_info = OnlineOpponentInfo(**result["your_info"])

    return OnlineGameStatusResponse(
        game_id=result["game_id"],
        join_code=result["join_code"],
        status=result["status"],
        your_color=result["your_color"],
        your_info=your_info,
        opponent=opponent,
        is_your_turn=result["is_your_turn"],
        winner=result["winner"],
        game_state=game.to_response(),
    )


@app.post("/games/online/{game_id}/leave", response_model=LeaveOnlineGameResponse)
async def leave_online_game(
    game_id: str,
    user: dict = Depends(get_user_or_anon)
):
    """
    Leave/abandon an online game. This forfeits the game.

    For waiting games, the game is simply cancelled.
    For playing games, the opponent wins by forfeit.
    """
    result = persistence.abandon_online_game(game_id, user["user_id"])

    if result is None:
        raise HTTPException(status_code=404, detail="Game not found")

    if "error" in result:
        if result["error"] == "not_authorized":
            raise HTTPException(status_code=403, detail="You are not a participant in this game")
        elif result["error"] == "cannot_abandon":
            raise HTTPException(status_code=409, detail=f"Cannot abandon game (status: {result.get('status')})")
        raise HTTPException(status_code=400, detail=result["error"])

    # Notify opponent via WebSocket and stop clocks
    if game_id in games:
        game = games[game_id]
        # Cancel abort timer if running
        if game.abort_timer:
            game.abort_timer.cancel()
            game.abort_timer = None
        # Cancel any disconnect timers
        for uid, timer in list(game.disconnect_timers.items()):
            timer.cancel()
        game.disconnect_timers.clear()
        for clock in game.player_clocks:
            if clock:
                clock.stop_turn()
        if game.clock_task and not game.clock_task.done():
            game.clock_task.cancel()
        if result.get("status") == "cancelled":
            # Waiting game cancelled — remove from memory
            del games[game_id]
        else:
            # Mark game as abandoned BEFORE broadcast so disconnect handler
            # (triggered when the leaving player's WS closes) won't show
            # a countdown timer to the opponent
            game.online_status = "abandoned"
            player_color = game.get_player_color(user["user_id"])
            if player_color is not None:
                game.resigned_by = player_color
            await broadcast_online_event(game, "game_abandoned", {
                "abandoning_user_id": user["user_id"],
                "winner": result.get("winner"),
                "reason": "left",
            })

            # Broadcast updated state so opponent's board reflects game is finished
            response = game.to_response()
            await broadcast_state(game, response)

    return LeaveOnlineGameResponse(
        status=result["status"],
        winner=result.get("winner"),
    )


async def broadcast_online_event(game: Game, event_type: str, data: dict):
    """Broadcast an online game event to all connected WebSocket clients."""
    message = {
        "type": event_type,
        "data": data
    }
    disconnected = []
    for ws in game.websockets:
        try:
            await ws.send_json(message)
        except Exception:
            disconnected.append(ws)

    for ws in disconnected:
        game.websockets.remove(ws)


# --- Game Browser Endpoints ---

class GameSummary(BaseModel):
    game_id: str
    player1_type: str
    player2_type: str
    player1_user_id: Optional[str]
    player2_user_id: Optional[str]
    player1_username: Optional[str]
    player2_username: Optional[str]
    status: str
    winner: Optional[int]
    move_count: int
    ply: int
    created_at: str
    updated_at: str
    ai_model_version: Optional[str]
    ai_simulations: int = 0


class GameListResponse(BaseModel):
    games: list[GameSummary]
    total: int
    page: int
    per_page: int
    total_pages: int


class GameFullResponse(BaseModel):
    game_id: str
    player1_type: str
    player2_type: str
    player1_user_id: Optional[str]
    player2_user_id: Optional[str]
    status: str
    winner: Optional[int]
    ply: int
    moves: list[int]
    moves_algebraic: list[str]
    created_at: str
    updated_at: str
    ai_model_version: Optional[str]
    client_type: Optional[str] = None


def _public_user_id(user_id: Optional[str]) -> Optional[str]:
    """User id safe to show other people: an anon id is that guest's whole
    credential (X-Anon-Id / ?anon_id=), so it is never returned."""
    return None if user_id and user_id.startswith("anon_") else user_id


def _public_game_summary(g: dict) -> "GameSummary":
    return GameSummary(**{**g,
        "player1_user_id": _public_user_id(g.get("player1_user_id")),
        "player2_user_id": _public_user_id(g.get("player2_user_id"))})


@app.get("/games", response_model=GameListResponse)
async def list_games(
    player_id: Optional[str] = None,
    status: Optional[str] = None,
    winner: Optional[int] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    page: int = 1,
    per_page: int = 20,
):
    """List games with filtering and pagination."""
    result = persistence.list_games(
        player_id=player_id,
        status=status,
        winner=winner,
        date_from=date_from,
        date_to=date_to,
        page=page,
        per_page=per_page,
    )
    return GameListResponse(
        games=[_public_game_summary(g) for g in result["games"]],
        total=result["total"],
        page=result["page"],
        per_page=result["per_page"],
        total_pages=result["total_pages"],
    )


@app.get("/games/{game_id}/full", response_model=GameFullResponse)
async def get_game_full(game_id: str):
    """Get full game data including all moves for replay."""
    data = persistence.get_game_full(game_id)
    if not data:
        raise HTTPException(status_code=404, detail="Game not found")

    return GameFullResponse(
        game_id=data["game_id"],
        player1_type=data["player1_type"],
        player2_type=data["player2_type"],
        player1_user_id=_public_user_id(data["player1_user_id"]),
        player2_user_id=_public_user_id(data["player2_user_id"]),
        status=data["status"],
        winner=data["winner"],
        ply=data["ply"],
        moves=data["moves"],
        moves_algebraic=data["moves_algebraic"],
        created_at=data["created_at"],
        updated_at=data["updated_at"],
        ai_model_version=data["ai_model_version"],
        client_type=data["client_type"],
    )


# --- Analysis Endpoints ---

class AnalyzePositionRequest(BaseModel):
    pieces: list[str]  # [p1_pieces, p2_pieces] as strings for JS precision
    balls: list[str]   # [p1_ball, p2_ball] as strings for JS precision
    current_player: int
    touched_mask: str = "0"  # String for JS precision
    has_passed: bool = False
    last_knight_dst: int = -1
    simulations: int = 200


class MoveAnalysis(BaseModel):
    move: int
    algebraic: str
    visits: int
    value: float
    policy: float


class AnalyzePositionResponse(BaseModel):
    value: float
    legal_moves: list[int]
    top_moves: list[MoveAnalysis]
    time_ms: int


class MoveClassification(BaseModel):
    move: int
    algebraic: str
    value_before: float
    value_after: float
    best_move: int
    best_move_algebraic: str
    best_value: float
    delta: float
    classification: str  # best, good, inaccuracy, mistake, blunder


class AnalyzeGameResponse(BaseModel):
    game_id: str
    move_analyses: list[MoveClassification]
    summary: dict  # counts by classification


def classify_move(delta: float) -> str:
    """Classify a move based on the difference from best."""
    if delta >= -0.02:
        return "best"
    elif delta >= -0.08:
        return "good"
    elif delta >= -0.15:
        return "inaccuracy"
    elif delta >= -0.30:
        return "mistake"
    else:
        return "blunder"


@app.post("/analyze", response_model=AnalyzePositionResponse)
async def analyze_position(request: AnalyzePositionRequest):
    """Analyze a single position without making a move."""
    start_time = time.time()

    # Reconstruct game state (convert strings to ints for internal use)
    state = GameState(
        pieces=[int(p) for p in request.pieces],
        balls=[int(b) for b in request.balls],
        current_player=request.current_player,
        touched_mask=int(request.touched_mask),
        has_passed=request.has_passed,
        last_knight_dst=request.last_knight_dst,
        ply=0,
        history=[],
    )

    if state.is_terminal():
        return AnalyzePositionResponse(
            value=1.0 if state.get_winner() == state.current_player else -1.0,
            legal_moves=[],
            top_moves=[],
            time_ms=0,
        )

    # Run MCTS analysis
    ev = get_evaluator()
    config = MCTSConfig(
        num_simulations=request.simulations,
        temperature=0.0,
        batch_size=16,
    )
    mcts = MCTS(ev, config)
    root = mcts.search_batched(state, add_noise=False)
    policy = mcts.get_policy(root)

    elapsed_ms = int((time.time() - start_time) * 1000)

    # Get analysis
    analysis = mcts.analyze(root, top_k=10)
    top_moves = [
        MoveAnalysis(
            move=m["move"],
            algebraic=m["algebraic"],
            visits=m["visits"],
            value=m["value"],
            policy=float(policy[m["move"]]) if m["move"] >= 0 else 0.0,
        )
        for m in analysis
    ]

    return AnalyzePositionResponse(
        value=root.value,
        legal_moves=get_legal_moves(state),
        top_moves=top_moves,
        time_ms=elapsed_ms,
    )


@app.post("/games/{game_id}/analyze", response_model=AnalyzeGameResponse)
async def analyze_game(game_id: str, simulations_per_position: int = 200):
    """Analyze an entire game, classifying each move."""
    # Get full game data
    data = persistence.get_game_full(game_id)
    if not data:
        raise HTTPException(status_code=404, detail="Game not found")

    moves = data["moves"]
    if not moves:
        return AnalyzeGameResponse(
            game_id=game_id,
            move_analyses=[],
            summary={"best": 0, "good": 0, "inaccuracy": 0, "mistake": 0, "blunder": 0},
        )

    # Replay through the game and analyze each position
    ev = get_evaluator()
    config = MCTSConfig(
        num_simulations=simulations_per_position,
        temperature=0.0,
        batch_size=16,
    )

    state = GameState.new_game()
    analyses = []
    summary = {"best": 0, "good": 0, "inaccuracy": 0, "mistake": 0, "blunder": 0}

    for move in moves:
        if state.is_terminal():
            break

        # Analyze position before the move
        mcts = MCTS(ev, config)
        root = mcts.search_batched(state, add_noise=False)
        best_move = mcts.select_move(root)

        # Get values from MCTS analysis
        analysis = mcts.analyze(root, top_k=10)
        best_value = analysis[0]["value"] if analysis else root.value

        # Find the value of the played move
        played_value = best_value
        for m in analysis:
            if m["move"] == move:
                played_value = m["value"]
                break

        # Calculate delta (best - played, from perspective of current player)
        delta = played_value - best_value

        classification = classify_move(delta)
        summary[classification] += 1

        analyses.append(MoveClassification(
            move=move,
            algebraic=move_to_algebraic(move),
            value_before=root.value,
            value_after=played_value,
            best_move=best_move,
            best_move_algebraic=move_to_algebraic(best_move),
            best_value=best_value,
            delta=delta,
            classification=classification,
        ))

        # Apply the move
        state.apply_move(move)

    return AnalyzeGameResponse(
        game_id=game_id,
        move_analyses=analyses,
        summary=summary,
    )


@app.get("/util/move", response_model=MoveConversionResponse)
async def convert_move(encoded: Optional[int] = None, algebraic: Optional[str] = None):
    """Convert between move formats."""
    if encoded is not None:
        src, dst = decode_move(encoded)
        return MoveConversionResponse(
            encoded=encoded,
            algebraic=move_to_algebraic(encoded),
            src=src,
            dst=dst
        )
    elif algebraic is not None:
        try:
            move = algebraic_to_move(algebraic)
            src, dst = decode_move(move)
            return MoveConversionResponse(
                encoded=move,
                algebraic=algebraic,
                src=src,
                dst=dst
            )
        except (ValueError, IndexError) as e:
            raise HTTPException(status_code=400, detail=f"Invalid algebraic notation: {algebraic}")
    else:
        raise HTTPException(status_code=400, detail="Provide either 'encoded' or 'algebraic' parameter")


# --- Arena API Models ---

class ArenaMatchData(BaseModel):
    """Arena match result data."""
    id: Optional[int] = None
    model1_version: str
    model2_version: str
    model1_wins: int
    model2_wins: int
    draws: int
    simulations: int = 800
    created_at: Optional[str] = None


class ArenaRatingData(BaseModel):
    """Arena ELO rating data."""
    id: Optional[int] = None
    model_version: str
    iteration: int
    simulations: int = 800
    elo_rating: float = 1000.0
    games_played: int = 0
    last_updated: Optional[str] = None


class ArenaMatchesResponse(BaseModel):
    """Response with arena matches."""
    matches: list[ArenaMatchData]
    count: int


class ArenaRatingsResponse(BaseModel):
    """Response with arena ratings."""
    ratings: list[ArenaRatingData]
    count: int


class ArenaSubmitMatchRequest(BaseModel):
    """Request to submit an arena match result."""
    model1_version: str
    model2_version: str
    model1_wins: int
    model2_wins: int
    draws: int
    simulations: int = 800


class ArenaSubmitMatchResponse(BaseModel):
    """Response after submitting arena match."""
    id: int
    status: str = "accepted"


class ArenaSubmitRatingRequest(BaseModel):
    """Request to submit/update an arena rating."""
    model_version: str
    iteration: int
    simulations: int = 800
    elo_rating: float
    games_played: int


class ArenaSubmitRatingResponse(BaseModel):
    """Response after submitting arena rating."""
    id: int
    status: str = "accepted"


class ArenaComputeRequest(BaseModel):
    """Request to compute ELO ratings."""
    anchor_model: str = "initial"
    simulations: Optional[int] = None


class ArenaClearResponse(BaseModel):
    """Response after clearing arena data."""
    matches_deleted: int
    ratings_deleted: int


# --- Arena API Endpoints ---

@app.get("/arena/matches", response_model=ArenaMatchesResponse)
async def get_arena_matches(
    model: Optional[str] = None,
    simulations: Optional[int] = None,
    limit: int = 100,
):
    """
    Get arena match history.

    Args:
        model: Filter to matches involving this model
        simulations: Filter by simulation count
        limit: Maximum number of matches to return
    """
    matches = persistence.get_arena_matches(
        model_version=model,
        simulations=simulations,
        limit=limit,
    )

    return ArenaMatchesResponse(
        matches=[ArenaMatchData(**m) for m in matches],
        count=len(matches),
    )


@app.post("/arena/matches", response_model=ArenaSubmitMatchResponse)
async def submit_arena_match(request: ArenaSubmitMatchRequest, _=Depends(require_training_key)):
    """Submit an arena match result."""
    match_id = persistence.save_arena_match(
        model1_version=request.model1_version,
        model2_version=request.model2_version,
        model1_wins=request.model1_wins,
        model2_wins=request.model2_wins,
        draws=request.draws,
        simulations=request.simulations,
    )

    return ArenaSubmitMatchResponse(id=match_id, status="accepted")


@app.get("/arena/ratings", response_model=ArenaRatingsResponse)
async def get_arena_ratings(
    simulations: Optional[int] = None,
    limit: int = 1000,
):
    """
    Get arena ELO ratings sorted by rating (descending).

    Args:
        simulations: Filter by simulation count (None = all)
        limit: Maximum number of ratings to return
    """
    ratings = persistence.get_arena_ratings(
        simulations=simulations,
        limit=limit,
    )

    return ArenaRatingsResponse(
        ratings=[ArenaRatingData(**r) for r in ratings],
        count=len(ratings),
    )


@app.post("/arena/ratings", response_model=ArenaSubmitRatingResponse)
async def submit_arena_rating(request: ArenaSubmitRatingRequest, _=Depends(require_training_key)):
    """Submit or update an arena ELO rating."""
    rating_id = persistence.save_arena_rating(
        model_version=request.model_version,
        iteration=request.iteration,
        elo_rating=request.elo_rating,
        games_played=request.games_played,
        simulations=request.simulations,
    )

    return ArenaSubmitRatingResponse(id=rating_id, status="accepted")


@app.post("/arena/compute")
async def compute_arena_ratings(request: ArenaComputeRequest = None, _=Depends(require_training_key)):
    """
    Recompute all ELO ratings from match history.

    Args:
        anchor_model: Model to anchor at 1000 ELO (default: "initial")
        simulations: Compute only for this simulation count (None = all)
    """
    if request is None:
        request = ArenaComputeRequest()

    from razzle.training.elo import compute_all_ratings, get_iteration_from_version

    # Get all simulation counts or just the specified one
    if request.simulations is not None:
        sim_counts = [request.simulations]
    else:
        all_matches = persistence.get_all_arena_matches()
        sim_counts = list(set(m["simulations"] for m in all_matches))
        sim_counts.sort()

    results = {}
    for sims in sim_counts:
        matches = persistence.get_all_arena_matches(simulations=sims)
        if not matches:
            continue

        ratings = compute_all_ratings(matches, anchor_model=request.anchor_model)

        # Save ratings to database
        for version, rating in ratings.items():
            iteration = get_iteration_from_version(version)
            persistence.save_arena_rating(
                model_version=version,
                iteration=iteration,
                elo_rating=rating.rating,
                games_played=rating.games_played,
                simulations=sims,
            )

        results[sims] = {
            version: {"elo": rating.rating, "games": rating.games_played}
            for version, rating in ratings.items()
        }

    return {
        "status": "computed",
        "simulation_counts": sim_counts,
        "ratings": results,
    }


@app.delete("/arena/clear", response_model=ArenaClearResponse)
async def clear_arena_data(_=Depends(require_training_key)):
    """Clear all arena matches and ratings."""
    result = persistence.clear_arena_data()
    return ArenaClearResponse(**result)


# --- Player/Leaderboard API Models ---

class PlayerData(BaseModel):
    """Player data (human or AI)."""
    player_id: str
    player_type: str  # 'human' or 'ai'
    user_id: Optional[str] = None
    username: Optional[str] = None  # username for human players
    model_version: Optional[str] = None
    simulations: Optional[int] = None
    display_name: str
    elo_rating: float
    elo_games_played: int
    created_at: str


class PlayerWithGamesData(PlayerData):
    """Player data with recent games."""
    recent_games: list[dict] = []


class PlayersListResponse(BaseModel):
    """Response with list of players."""
    players: list[PlayerData]
    count: int


class LeaderboardResponse(BaseModel):
    """Leaderboard response."""
    players: list[PlayerData]
    count: int


# --- Player/Leaderboard API Endpoints ---

@app.get("/players", response_model=PlayersListResponse)
async def list_players(
    player_type: Optional[str] = None,
    limit: int = 100,
    min_games: int = 0,
):
    """
    List all players.

    Args:
        player_type: Filter by 'human' or 'ai' (None = all)
        limit: Maximum number of players to return
        min_games: Minimum games played to be included
    """
    if player_type and player_type not in ("human", "ai"):
        raise HTTPException(status_code=400, detail="player_type must be 'human' or 'ai'")

    players = persistence.get_leaderboard(
        player_type=player_type,
        limit=limit,
        min_games=min_games,
    )

    return PlayersListResponse(
        players=[PlayerData(**p) for p in players],
        count=len(players),
    )


@app.get("/players/{player_id}", response_model=PlayerWithGamesData)
async def get_player(player_id: str, include_games: bool = True, games_limit: int = 20):
    """
    Get a player by ID with optional recent games.

    Args:
        player_id: The player ID
        include_games: Whether to include recent games (default: True)
        games_limit: Maximum recent games to include (default: 20)
    """
    player = persistence.get_player(player_id)
    if player is None:
        raise HTTPException(status_code=404, detail="Player not found")

    recent_games = []
    if include_games:
        recent_games = persistence.get_player_recent_games(player_id, limit=games_limit)

    return PlayerWithGamesData(
        **player,
        recent_games=recent_games,
    )


@app.get("/leaderboard", response_model=LeaderboardResponse)
async def get_leaderboard(
    player_type: Optional[str] = None,
    limit: int = 50,
    min_games: int = 1,
):
    """
    Get the ELO leaderboard.

    Args:
        player_type: Filter by 'human' or 'ai' (None = all)
        limit: Maximum number of players to return (default: 50)
        min_games: Minimum games played to be included (default: 1)
    """
    if player_type and player_type not in ("human", "ai"):
        raise HTTPException(status_code=400, detail="player_type must be 'human' or 'ai'")

    players = persistence.get_leaderboard(
        player_type=player_type,
        limit=limit,
        min_games=min_games,
    )

    return LeaderboardResponse(
        players=[PlayerData(**p) for p in players],
        count=len(players),
    )


# --- Account game history ---

class HistoryOpponent(BaseModel):
    type: str  # 'ai', 'human', or 'local' (pass-and-play)
    name: str
    user_id: Optional[str] = None
    username: Optional[str] = None
    ai_level: Optional[int] = None
    ai_model: Optional[str] = None
    ai_simulations: Optional[int] = None


class HistoryGame(BaseModel):
    game_id: str
    mode: str  # 'ai', 'online', or 'local'
    game_mode: str = "realtime"
    your_color: int
    opponent: HistoryOpponent
    result: Optional[str]  # 'win', 'loss', 'draw', 'in_progress', 'abandoned', 'aborted'; None for pass-and-play
    winner: Optional[int]
    resigned: bool = False
    move_count: int
    created_at: str
    updated_at: str
    finished_at: Optional[str] = None


class HistoryResponse(BaseModel):
    games: list[HistoryGame]
    total: int
    page: int
    per_page: int
    total_pages: int


class RecordCounts(BaseModel):
    wins: int = 0
    losses: int = 0
    draws: int = 0
    games: int = 0


class LevelRecord(RecordCounts):
    level: int


class AIRecord(RecordCounts):
    by_level: list[LevelRecord] = []


class GameSummaryStats(BaseModel):
    vs_ai: AIRecord
    vs_human: RecordCounts
    highest_ai_level_beaten: int = 0
    auto_match_level: Optional[int] = None
    auto_match_level_updated_at: Optional[str] = None


class AIProgress(BaseModel):
    current_level: Optional[int] = None
    current_level_updated_at: Optional[str] = None
    highest_level_beaten: int = 0


class AIProgressUpdate(BaseModel):
    current_level: Optional[int] = Field(default=None, ge=1, le=100)
    current_level_updated_at: Optional[str] = Field(default=None, max_length=64, description="ISO UTC time the level last changed on the client.")
    highest_level_beaten: Optional[int] = Field(default=None, ge=0, le=100)


@app.get("/me/games", response_model=HistoryResponse)
async def get_my_game_history(
    page: int = 1,
    per_page: int = 20,
    mode: Optional[str] = None,
    user: dict = Depends(require_auth),
):
    """The signed-in user's games (newest first) with opponent and result."""
    if mode and mode not in ("ai", "online", "local"):
        raise HTTPException(status_code=400, detail="mode must be 'ai', 'online' or 'local'")
    return persistence.get_user_game_history(user["user_id"], page=page, per_page=per_page, mode=mode)


@app.get("/me/summary", response_model=GameSummaryStats)
async def get_my_game_summary(user: dict = Depends(require_auth)):
    """W/L/D vs AI (by level) and vs humans, highest AI level beaten, auto-match level."""
    return persistence.get_user_game_summary(user["user_id"])


@app.get("/me/ai-progress", response_model=AIProgress)
async def get_my_ai_progress(user: dict = Depends(require_auth)):
    """The account's stored auto-match level and highest AI level beaten."""
    return persistence.get_user_ai_progress(user["user_id"])


@app.put("/me/ai-progress", response_model=AIProgress)
async def update_my_ai_progress(request: AIProgressUpdate, user: dict = Depends(require_auth)):
    """Merge this device's AI progress into the account; returns the merged record.

    Highest level beaten takes the max; the current level is last-writer-wins
    by current_level_updated_at.
    """
    return persistence.update_user_ai_progress(
        user["user_id"],
        current_level=request.current_level,
        current_level_updated_at=request.current_level_updated_at,
        highest_level_beaten=request.highest_level_beaten,
    )


# --- WebSocket ---

async def broadcast_state(game: Game, state: GameStateResponse):
    """Broadcast state update to all connected clients."""
    message = {
        "type": "state",
        "data": state.model_dump()
    }
    disconnected = []
    for ws in game.websockets:
        try:
            await ws.send_json(message)
        except Exception:
            disconnected.append(ws)

    for ws in disconnected:
        game.websockets.remove(ws)


async def broadcast_thinking(game: Game, simulations_done: int, total: int, best_move: str, value: float):
    """Broadcast AI thinking progress."""
    message = {
        "type": "thinking",
        "data": {
            "simulations_done": simulations_done,
            "simulations_total": total,
            "current_best": best_move,
            "value": value
        }
    }
    for ws in game.websockets:
        try:
            await ws.send_json(message)
        except Exception:
            pass


async def send_error(ws: WebSocket, message: str, code: str):
    """Send error message to client."""
    await ws.send_json({
        "type": "error",
        "data": {"message": message, "code": code}
    })


# Grace period for disconnect before auto-forfeit (in seconds)
DISCONNECT_GRACE_PERIOD = 120  # 2 minutes

# Time allowed for first move before game is aborted (in seconds)
FIRST_MOVE_TIMEOUT = 30


def start_abort_timer(game: Game):
    """Start a timer that aborts the game if no move is made within FIRST_MOVE_TIMEOUT."""
    async def _abort_timer():
        await asyncio.sleep(FIRST_MOVE_TIMEOUT)
        # Only abort if game is still at ply 0 and actively playing
        if game.state.ply == 0 and game.online_status == "playing":
            game.online_status = "abandoned"
            persistence.update_online_game_status(game.game_id, "abandoned", winner=None)
            # Stop clocks if running
            for clock in game.player_clocks:
                if clock:
                    clock.stop_turn()
            if game.clock_task:
                game.clock_task.cancel()
                game.clock_task = None
            await broadcast_online_event(game, "game_abandoned", {
                "reason": "no_first_move",
                "abandoning_user_id": None,
                "winner": None,
            })

    if game.abort_timer:
        game.abort_timer.cancel()
    game.abort_timer = asyncio.create_task(_abort_timer())


async def handle_player_disconnect(game: Game, user_id: str):
    """Handle player disconnect with grace period.

    Only starts the grace period if the game is still actively playing.
    If the game is already over (abandoned, finished), this is a no-op.
    """
    player_color = game.get_player_color(user_id)
    if player_color is not None:
        game.player_connected[player_color] = False

        # Don't start grace period or notify if game is already over
        if game.online_status not in ("playing",):
            return

        # Notify opponent
        await broadcast_online_event(game, "opponent_disconnected", {
            "user_id": user_id,
            "color": player_color,
            "grace_period": DISCONNECT_GRACE_PERIOD,
        })

        # Start grace period timer
        async def disconnect_timer():
            await asyncio.sleep(DISCONNECT_GRACE_PERIOD)
            # Check if still disconnected
            if not game.player_connected[player_color] and game.online_status == "playing":
                # Auto-forfeit
                winner = 1 - player_color  # Opponent wins
                game.online_status = "abandoned"
                persistence.update_online_game_status(game.game_id, "abandoned", winner)

                await broadcast_online_event(game, "game_abandoned", {
                    "reason": "disconnect_timeout",
                    "abandoning_user_id": user_id,
                    "winner": winner,
                })

        # Cancel existing timer if any
        if user_id in game.disconnect_timers:
            game.disconnect_timers[user_id].cancel()

        game.disconnect_timers[user_id] = asyncio.create_task(disconnect_timer())


async def handle_player_reconnect(game: Game, user_id: str):
    """Handle player reconnection."""
    player_color = game.get_player_color(user_id)
    if player_color is not None:
        game.player_connected[player_color] = True

        # Cancel disconnect timer
        if user_id in game.disconnect_timers:
            game.disconnect_timers[user_id].cancel()
            del game.disconnect_timers[user_id]

        # Notify opponent
        await broadcast_online_event(game, "opponent_reconnected", {
            "user_id": user_id,
            "color": player_color,
        })


def extract_user_from_websocket(websocket: WebSocket) -> Optional[str]:
    """Extract user_id from WebSocket cookies (JWT auth or anonymous session).

    The native iOS app can't send cross-site cookies on the WS handshake
    (WKWebView tracking prevention), so two fallbacks are accepted:
    ?ticket=<one-time 60s ticket from /auth/ws-ticket> for logged-in users,
    and ?anon_id=<id> for anonymous play. Long-lived JWTs via query param are
    deliberately NOT supported — tokens in URLs end up in access logs.
    """
    # One-time ws ticket (native logged-in clients; see /auth/ws-ticket)
    ws_ticket = websocket.query_params.get("ticket")
    if ws_ticket:
        user_id = _consume_ticket(_WS_TICKETS, ws_ticket)
        if user_id:
            return user_id

    cookies = websocket.cookies
    token = cookies.get(AUTH_COOKIE_NAME)
    if token:
        user_id = decode_jwt_token(token)
        if user_id:
            return user_id
    # Fall back to anonymous cookie, then anon_id query param
    anon_id = cookies.get(ANON_COOKIE_NAME)
    if not anon_id:
        candidate = websocket.query_params.get("anon_id")
        if candidate and ANON_ID_RE.match(candidate):
            anon_id = candidate
    if anon_id:
        return f"anon_{anon_id}"
    return None


@app.websocket("/games/{game_id}/ws")
async def websocket_endpoint(websocket: WebSocket, game_id: str):
    """WebSocket endpoint for real-time game updates.

    For online games, authentication is required and only the current player can make moves.
    For local games (AI/PvP), authentication is optional.
    """
    if game_id not in games:
        await websocket.accept()
        await websocket.close(code=4004, reason="Game not found")
        return

    game = games[game_id]
    user_id = None

    # For online games, require authentication
    if game.is_online_game():
        await websocket.accept()
        user_id = extract_user_from_websocket(websocket)

        if not user_id:
            await send_error(websocket, "Authentication required for online games", "AUTH_REQUIRED")
            await websocket.close(code=4001, reason="Authentication required")
            return

        # Check if user is a player in this game
        player_color = game.get_player_color(user_id)
        if player_color is None:
            await send_error(websocket, "You are not a participant in this game", "NOT_AUTHORIZED")
            await websocket.close(code=4003, reason="Not authorized")
            return

        # Close any previous WS from the same user (prevents duplicate connections
        # from React strict mode double-mount or stale reconnects)
        old_ws = game.player_websockets.get(user_id)
        if old_ws and old_ws != websocket:
            try:
                if old_ws in game.websockets:
                    game.websockets.remove(old_ws)
                await old_ws.close(code=4008, reason="Superseded by new connection")
            except Exception:
                pass  # Already closed

        # Register connection
        game.player_websockets[user_id] = websocket
        game.player_connected[player_color] = True
        await handle_player_reconnect(game, user_id)
    else:
        await websocket.accept()

    game.websockets.append(websocket)

    # Send initial state with online game info
    initial_data = game.to_response().model_dump()
    if game.is_online_game():
        initial_data["online_status"] = game.online_status
        initial_data["your_color"] = game.get_player_color(user_id) if user_id else None
        initial_data["opponent_connected"] = game.player_connected[1 - game.get_player_color(user_id)] if user_id else None

    await websocket.send_json({
        "type": "state",
        "data": initial_data
    })

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")

            if msg_type == "move":
                move = data.get("data", {}).get("move")
                if move is None:
                    await send_error(websocket, "Move not specified", "INVALID_REQUEST")
                    continue

                # For online games, check if it's this player's turn
                if game.is_online_game() and user_id:
                    if not game.can_user_move(user_id):
                        await send_error(websocket, "Not your turn", "NOT_YOUR_TURN")
                        continue

                if game.state.is_terminal():
                    await send_error(websocket, "Game already finished", "GAME_FINISHED")
                    continue

                legal_moves = get_legal_moves(game.state)
                if move not in legal_moves:
                    logging.warning(
                        f"INVALID_MOVE: game={game_id} user={user_id} move={move} "
                        f"legal_moves={legal_moves} current_player={game.state.current_player} "
                        f"has_passed={game.state.has_passed} ply={game.state.ply} "
                        f"touched_mask={game.state.touched_mask} "
                        f"balls={game.state.balls} pieces={game.state.pieces}"
                    )
                    await send_error(websocket, "Invalid move", "INVALID_MOVE")
                    continue

                # Check player clock before move
                current = game.state.current_player
                if game.player_clocks[current] and game.player_clocks[current].is_expired():
                    await send_error(websocket, "Time expired", "TIME_EXPIRED")
                    continue

                # Check correspondence deadline before move
                if game.is_correspondence() and game.move_deadline:
                    now_utc = datetime.utcnow().isoformat() + 'Z'
                    if now_utc > game.move_deadline:
                        await send_error(websocket, "Move deadline expired", "TIME_EXPIRED")
                        continue

                old_player = game.state.current_player
                game.state.apply_move(move)
                new_player = game.state.current_player
                game.moves.append(move)  # Track in memory
                persistence.save_game(game_id, game.state)  # Persist state
                persistence.append_move(game_id, move)  # Record move

                # Cancel abort timer on first move
                if game.abort_timer:
                    game.abort_timer.cancel()
                    game.abort_timer = None

                # Switch player clocks if turn changed
                if old_player != new_player and game.player_clocks[old_player]:
                    game.player_clocks[old_player].stop_turn()
                    if not game.is_game_over() and game.player_clocks[new_player]:
                        game.player_clocks[new_player].start_turn()
                    # Persist time remaining
                    persistence.save_time_remaining(game.game_id, [
                        game.player_clocks[0].get_remaining() if game.player_clocks[0] else 0.0,
                        game.player_clocks[1].get_remaining() if game.player_clocks[1] else 0.0,
                    ])

                # Update correspondence deadline on turn change
                if old_player != new_player and game.is_correspondence() and game.days_per_move:
                    if not game.is_game_over():
                        deadline = (datetime.utcnow() + timedelta(days=game.days_per_move)).isoformat() + 'Z'
                        game.move_deadline = deadline
                        persistence.set_move_deadline(game.game_id, deadline)
                    else:
                        game.move_deadline = None
                        persistence.set_move_deadline(game.game_id, None)

                # Check for game over and update ELO
                game.check_and_update_elo()

                # Update online status if game finished
                if game.is_online_game() and game.state.is_terminal():
                    game.online_status = "finished"
                    persistence.update_online_game_status(game.game_id, "finished", game.state.get_winner())

                response = game.to_response()
                await broadcast_state(game, response)

                # Check for game over
                if game.state.is_terminal():
                    winner = game.state.get_winner()
                    reason = "ball_reached_goal" if winner is not None else "draw"
                    await broadcast_online_event(game, "game_over", {
                        "winner": winner,
                        "reason": reason
                    })

            elif msg_type == "turn":
                turn_moves = data.get("data", {}).get("moves")
                if not turn_moves or not isinstance(turn_moves, list):
                    await send_error(websocket, "Moves list not specified", "INVALID_REQUEST")
                    continue

                try:
                    await process_turn(game, game_id, turn_moves, user_id=user_id)
                except TurnError as e:
                    await send_error(websocket, e.message, e.code)

            elif msg_type == "ai_move":
                # AI moves not allowed in online games
                if game.is_online_game():
                    await send_error(websocket, "AI moves not allowed in online games", "NOT_ALLOWED")
                    continue

                simulations = data.get("data", {}).get("simulations", 800)

                if game.state.is_terminal():
                    await send_error(websocket, "Game already finished", "GAME_FINISHED")
                    continue

                # Mid-pass positions have narrow trees — use fewer sims
                sims = simulations
                if game.state.has_passed:
                    sims = max(50, sims // 10)

                # Run AI with batched search
                ev = get_evaluator()
                # Use temperature for opening diversity (first 2-3 moves = ~6 ply)
                temperature = 1.0 if game.state.ply < 6 else 0.0
                config = MCTSConfig(num_simulations=sims, temperature=temperature, batch_size=16)
                mcts = MCTS(ev, config)
                root = mcts.search_batched(game.state, add_noise=False)
                move = mcts.select_move(root)

                game.state.apply_move(move)
                game.moves.append(int(move))
                persistence.save_game(game_id, game.state)  # Persist state
                persistence.append_move(game_id, move)  # Record move

                # Check for game over and update ELO
                game.check_and_update_elo()

                response = game.to_response()
                await broadcast_state(game, response)

                # Check for game over
                if game.state.is_terminal():
                    winner = game.state.get_winner()
                    reason = "ball_reached_goal" if winner is not None else "draw"
                    await websocket.send_json({
                        "type": "game_over",
                        "data": {"winner": winner, "reason": reason}
                    })

            elif msg_type == "undo":
                # Undo not allowed in online games
                if game.is_online_game():
                    await send_error(websocket, "Undo not allowed in online games", "NOT_ALLOWED")
                    continue

                if not game.state.history:
                    await send_error(websocket, "Nothing to undo", "INVALID_REQUEST")
                    continue

                game.state.undo_move()
                if game.moves:
                    game.moves.pop()
                persistence.save_game(game_id, game.state)  # Persist state
                persistence.pop_move(game_id)  # Remove move from history
                response = game.to_response()
                await broadcast_state(game, response)

            elif msg_type == "resign":
                if not game.is_online_game() or not user_id:
                    await send_error(websocket, "Resign only available for online games", "NOT_ALLOWED")
                    continue
                if game.is_game_over():
                    await send_error(websocket, "Game already finished", "GAME_FINISHED")
                    continue
                player_color = game.get_player_color(user_id)
                if player_color is None:
                    await send_error(websocket, "You are not a participant", "NOT_ALLOWED")
                    continue

                # Mark resignation
                game.resigned_by = player_color

                # Stop clocks
                for clock in game.player_clocks:
                    if clock:
                        clock.stop_turn()
                if game.clock_task and not game.clock_task.done():
                    game.clock_task.cancel()

                # Update ELO ratings
                game.check_and_update_elo()

                # Persist the resignation
                winner = game.get_winner()
                persistence.update_game_result(
                    game_id,
                    winner=winner,
                    player1_player_id=game.player_ids[0],
                    player2_player_id=game.player_ids[1]
                )

                # Broadcast game over with resignation reason
                await broadcast_online_event(game, "game_over", {
                    "winner": winner,
                    "reason": "resignation",
                })

                # Also broadcast updated state so boards reflect game is finished
                response = game.to_response()
                await broadcast_state(game, response)

            elif msg_type == "rematch_request":
                if not game.is_online_game() or not user_id:
                    await send_error(websocket, "Rematch only available for online games", "NOT_ALLOWED")
                    continue
                if not game.is_game_over():
                    await send_error(websocket, "Game is not finished", "GAME_NOT_FINISHED")
                    continue
                if game.rematch_pending_from:
                    await send_error(websocket, "Rematch already pending", "ALREADY_PENDING")
                    continue

                game.rematch_pending_from = user_id
                player_color = game.get_player_color(user_id)
                await broadcast_online_event(game, "rematch_offered", {
                    "from_color": player_color,
                })

            elif msg_type == "rematch_accept":
                if not game.is_online_game() or not user_id:
                    await send_error(websocket, "Not an online game", "NOT_ALLOWED")
                    continue
                if not game.rematch_pending_from:
                    await send_error(websocket, "No rematch pending", "NO_PENDING")
                    continue
                if game.rematch_pending_from == user_id:
                    await send_error(websocket, "Cannot accept your own rematch", "INVALID_REQUEST")
                    continue

                # Create new game with swapped colors
                old_p1 = game.player_user_ids[0]
                old_p2 = game.player_user_ids[1]
                # Swap: old blue becomes red, old red becomes blue
                new_result = persistence.create_online_game(
                    host_user_id=old_p2 or old_p1,  # new host
                    host_color=0,
                    time_control=game.time_control,
                    increment=game.increment,
                    game_mode=game.game_mode,
                    days_per_move=game.days_per_move,
                    client_type="webapp",
                )
                new_game_id = new_result["game_id"]

                # Create in-memory game
                new_game = Game(
                    game_id=new_game_id,
                    player1_type="human",
                    player2_type="human",
                    ai_simulations=0,
                    bot_type="mcts",
                    time_control=game.time_control,
                    increment=game.increment,
                    online_status="playing",
                    join_code=new_result["join_code"],
                    game_mode=game.game_mode,
                    days_per_move=game.days_per_move,
                )
                # Swap colors: old P1 (blue) -> new P2 (red), old P2 (red) -> new P1 (blue)
                new_game.player_user_ids[0] = old_p2
                new_game.player_user_ids[1] = old_p1
                games[new_game_id] = new_game

                # Update persistence for the guest join
                persistence.join_online_game(
                    join_code=new_result["join_code"],
                    guest_user_id=old_p1 or old_p2,
                )

                if new_game.is_correspondence():
                    # Set initial move deadline for correspondence rematch
                    deadline = (datetime.utcnow() + timedelta(days=new_game.days_per_move)).isoformat() + 'Z'
                    new_game.move_deadline = deadline
                    persistence.set_move_deadline(new_game_id, deadline)
                else:
                    # Start clocks for realtime rematch
                    start_player_clocks(new_game)

                # Notify both players
                await broadcast_online_event(game, "rematch_created", {
                    "new_game_id": new_game_id,
                })

            elif msg_type == "rematch_decline":
                if not game.is_online_game() or not user_id:
                    await send_error(websocket, "Not an online game", "NOT_ALLOWED")
                    continue
                game.rematch_pending_from = None
                await broadcast_online_event(game, "rematch_declined", {})

            elif msg_type == "ping":
                # Keep-alive ping
                await websocket.send_json({"type": "pong"})

            else:
                await send_error(websocket, f"Unknown message type: {msg_type}", "INVALID_REQUEST")

    except WebSocketDisconnect:
        pass
    finally:
        if websocket in game.websockets:
            game.websockets.remove(websocket)

        # Handle online game disconnect
        if game.is_online_game() and user_id:
            if user_id in game.player_websockets:
                del game.player_websockets[user_id]
            await handle_player_disconnect(game, user_id)


# --- Entry Point ---

def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the server."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
