# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

"Fafnir Online" — a 2-player real-time stone-bidding game server (Socket.IO + FastAPI), plus a set of
CLI/GUI clients, AI bidding bots, and a separate PyTorch self-play reinforcement-learning pipeline that
trains bots to play it.

## Running the server and clients

There's a `venv/` checked into the repo (Windows). Activate it or use its interpreter directly.

```powershell
# activate
venv\Scripts\Activate.ps1

# run the server (Socket.IO/FastAPI app, default port 8765 expected by clients)
uvicorn server:socket_app --host 0.0.0.0 --port 8765 --reload

# human player CLI
python clients/human_cli.py --url http://127.0.0.1:8765 --room room1 --name Alice

# scripted AI opponent (simple heuristic bot)
python clients/ai_bot_sample.py --url http://127.0.0.1:8765 --room room1 --name Bot

# "Hydra" strategy bot (marginal-EV based bidding, see clients/ai_bot_ohashi_claude.py)
python clients/ai_bot_ohashi_claude.py --url http://127.0.0.1:8765 --room room1 --name Hydra

# Tkinter spectator GUI (full-visibility view of both hands)
python clients/spectator_gui.py --url http://127.0.0.1:8765 --room room1
```

### Running the RL pipeline (`machine_learning/`)

These scripts are standalone (no server/socket needed — `fafnir_env.py` simulates the game in-process)
and must be run with `machine_learning/` as the working directory, since `train.py`/`policy_wrapper.py`
import `fafnir_env`/`network`/`agent` as top-level modules, not a package:

```powershell
cd machine_learning

# quick self-check of one env/module in isolation
python fafnir_env.py     # runs one greedy-vs-greedy game end to end
python network.py        # forward-pass + act() smoke test
python agent.py           # one rollout + one PPO update smoke test

# full self-play training run (writes checkpoints/model_iter{N:05d}.pt and train_log.csv)
python train.py --n-iters 2000 --n-steps 512 --eval-interval 50 --save-interval 100

# resume from a checkpoint
python train.py --resume checkpoints/model_iter01000.pt
```

`train.py --help` lists every tunable (schedule: `--n-steps/--n-iters/--eval-interval/--save-interval
/--eval-games/--win-bonus`; PPO: `--gamma/--lam/--clip-eps/--lr/--epochs/--batch-size/--c1/--c2`; paths:
`--checkpoint-dir/--log-path/--resume`) — defaults live at the top of `train.py`.

There is no test suite, lint config, or build step in this repo — don't invent one. Verify changes by
running the server and driving it with a client (or two clients for a full 2-player game) and reading
the server's stdout logs, which are deliberately verbose (see "Server-side logging" below).

There is no `requirements.txt` install script beyond `pip install -r requirements.txt`; the RL pipeline
additionally needs `torch` (not listed in `requirements.txt`, install separately: `pip install torch`).

## Architecture

### Game server (`server.py`)

Single-file authoritative game server. Key structures:

- `Room` — one game table; holds up to 2 player socket ids (`sids`) plus any number of `spectators`,
  and an in-memory `action_log` (last 200 entries) used for the activity feed. `rooms: Dict[str, Room]`
  is the process-global table, keyed by `room_id` from the client. There is no persistence — restarting
  the server drops all games.
- `Game` / `Player` (dataclasses) — the actual round/turn/score state for one room. `GameState` in
  `machine_learning/fafnir_env.py` is an independent re-implementation of the same rules for RL, kept in
  sync by hand (see below) — it is **not** imported from `server.py`.
- Socket.IO events drive everything: `join_room`, `submit_bid`, `proceed_phase`, `restart_game`, plus
  server→client `state_update`, `action`, `room_notice`, `bid_rejected`, `player_assigned`. There are no
  HTTP endpoints besides `GET /` (a health/room-list check).
- View building is asymmetric: `build_state(room, viewer_index, viewer_mode)` returns a different payload
  per viewer — `"player"` mode only reveals that player's own hand/bid; `"spectator_full"` reveals both
  hands and both bids. Never leak a player's hand to their opponent when touching this function.
- Game flow is a phase state machine: `BIDDING → RESULT → BIDDING → ... → ROUND_END → BIDDING → ... →
GAME_END`. `current_bidder` enforces strict turn order during BIDDING (unlike the RL env, which takes
  simultaneous bids from both players — see below). `proceed_phase` requires both players to acknowledge
  (`ok_ready`) before advancing out of RESULT/ROUND_END.
- Auction resolution (`resolve_auction`) and round scoring (`compute_hand_score_for_player`,
  `rank_colors_by_total_in_hands`) are the core rules: highest color-total in-hand across both players
  ranks 1st/2nd/other, which sets the per-color point value (3 / 2 / -1) for scoring at round end; gold
  is always +1/stone. Bids can't include a color present in the current `offer` (`offer_color_conflict`).
  Trash accumulation per color triggers forced round end at `TRASH_LIMIT` (6); the bag running low
  (`< 2`) also forces round end. First to `SCORE_TO_WIN` (1000) wins the game.
- `server_old.py` is a superseded earlier version of the same server (different `SCORE_TO_WIN`, minor
  rule differences) — kept for reference only; don't edit it, and don't assume it matches `server.py`.

### Protocol (`protocol.py`)

Dataclass shapes (`GameStateView`, `PlayerView`) intended as the wire-format contract, but `server.py`'s
`build_state()` currently builds plain dicts by hand rather than instantiating these — if you change the
state payload shape, keep both in sync (or at least be aware they can drift).

### Clients (`clients/`)

All Socket.IO clients follow the same pattern: connect → `join_room` → maintain `last_state` from
`state_update` → act based on `phase`/`current_bidder`. Bots use a `brain_loop()` polling `last_state`
every ~0.1s rather than reacting only to socket events, and debounce `proceed_phase`/`submit_bid` per
phase (`round`,`turn`) key to survive duplicate `state_update`s.

- `human_cli.py` — interactive terminal client (type stone indices to bid, `no bid`, `ok`/Enter to
  proceed, `restart`).
- `ai_bot_sample.py` — minimal random-ish bidding bot; a reference implementation of the client contract.
- `ai_bot_ohashi_claude.py` ("Hydra") and `ai_bot_ohashi2.py` — heavier heuristic bots that track opponent
  bid/silence history per color and compute a marginal expected-value model to decide what to bid
  (see the module docstring in `ai_bot_ohashi_claude.py` for the strategy write-up). These are
  self-contained heuristics, unrelated to the PyTorch RL model.
- `spectator_gui.py` — Tkinter GUI with full hand visibility, coin rendering, and an action-log feed.

### Reinforcement learning (`machine_learning/`)

A separate, self-contained PPO self-play pipeline that does **not** talk to `server.py` over the network
— it reimplements the game rules directly in-process for speed.

- `fafnir_env.py` — Gym-style `FafnirEnv` (`reset()`/`step(bids)`) reimplementing the server's rules.
  Note real differences from `server.py`, not just refactoring: `SCORE_TO_WIN=40` here vs `1000` in the
  live server, `PENALTY_THRESHOLD=5` zeroes out a color's score at 5+ held (server just stops scoring
  bonus/malus past `cnt>=5` similarly but check both if changing scoring), and `step()` takes **both**
  players' bids simultaneously per call rather than enforcing the server's strict per-turn
  `current_bidder` order. `get_state_vector()` is the fixed 23-dim float encoding used as NN input.
- `network.py` — `FafnirNet`: shared `SharedEncoder` (BatchNorm + 3×Linear/ReLU/Dropout) feeding a
  multi-head categorical `PolicyHead` (one independent 0..5-bid-count distribution per color, avoiding
  combinatorial action space explosion) and a scalar `ValueHead`. `act()` applies legal-move masking
  (forbidden offer colors, hand-count ceiling) directly on the logits before sampling.
- `agent.py` — `PPOAgent` + `ReplayBuffer`: standard PPO-clip with GAE(`gamma=0.99`, `lam=0.95`),
  `clip_eps=0.2`. Buffer is on-policy and cleared after every `update()`.
- `train.py` — self-play training loop, one iteration = `collect_rollout()` (fixed `N_STEPS`=512 steps,
  not per-episode) → bootstrap `last_value` from the current state → `agent.update()` (PPO) → optional
  `evaluate_vs_greedy()` every `--eval-interval` iters → optional checkpoint every `--save-interval` iters.
  Both P0 and P1 act with the _same_ network (true self-play), but only **P0's** transitions go into the
  replay buffer — P1 is only there to generate an opponent, its experience is discarded. Rewards are
  **relative** (P0's round-score add minus P1's `score_adds`), not absolute, zero on non-round-ending
  steps, plus a flat `±WIN_BONUS` (default 10.0) folded into the final step's reward on game end — see
  the module docstring for the full rationale. `evaluate_vs_greedy()` always plays the agent as P0 in
  deterministic mode against the hand-written `greedy_bid()` heuristic (same logic as `fafnir_env.py`'s
  `__main__` block) as P1, and reports win rate over `--eval-games` (default 50) games. `Logger` appends
  one CSV row per iteration to `--log-path` (default `train_log.csv`, columns: `iter,elapsed_sec,
policy_loss,value_loss,entropy,mean_reward,win_rate_vs_greedy` — win rate blank on non-eval iters).
  Checkpoints always land in `--checkpoint-dir` (default `checkpoints/`) as `model_iter{iter:05d}.pt`,
  plus a final save at `--n-iters`. `--resume <path>` loads a checkpoint's weights before training
  continues (optimizer state is not restored, only the network's `state_dict`).
- `policy_wrapper.py` — `ModelPolicy`: loads a checkpoint and re-derives the same 23-dim state vector
  from a live client's `last_state` dict (independent third implementation of that encoding — keep in
  sync with `fafnir_env.get_state_vector()` if the observation shape changes), so a trained checkpoint
  can replace `choose_bid()` in a Socket.IO bot like `ai_bot_sample.py`.
- `checkpoints/*.pt` — saved model snapshots from prior training runs; `train_log.csv` has historical
  training metrics.

If you touch scoring, bidding legality, or round/game-end conditions, remember there are **three**
independent implementations that can silently drift: `server.py` (live authoritative rules),
`fafnir_env.py` (RL training rules), and the state-vector encodings duplicated across
`fafnir_env.get_state_vector()` and `policy_wrapper._encode_state()`.
