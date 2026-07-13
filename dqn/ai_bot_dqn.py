"""
ai_bot_dqn.py
学習済みDQNモデルで対戦する Socket.IO ボット。

machine_learning/ai_bot.py（PPOモデル対応版）をベースに、
policy_wrapper.ModelPolicy → policy_wrapper_dqn.DQNPolicy に
差し替えたもの。クライアントの動作（brain_loop / debounce 等）は同じ。

実行方法:
    cd project/dqn
    python ai_bot_dqn.py --url http://127.0.0.1:8765 --room room1 --name DQN --model checkpoints/dqn_step0200000.pt
"""
import asyncio
import argparse
import os
import random
import sys
from typing import Any, Dict, List, Optional

import socketio

# 同ディレクトリのモジュールをどこから実行しても解決できるようにする
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from policy_wrapper_dqn import DQNPolicy  # noqa: E402

MODEL_PATH = "checkpoints/dqn_step0200000.pt"  # ← 使いたいチェックポイントに変更
_policy = DQNPolicy(model_path=MODEL_PATH, epsilon=0.0)

sio = socketio.AsyncClient(reconnection=True)

cfg = {"room": "room1", "name": "DQN", "url": "http://127.0.0.1:8765"}

my_index: Optional[int] = None
last_state: Optional[Dict[str, Any]] = None

_action_lock = asyncio.Lock()
_last_emit_ts = 0.0
_ok_sent_key: Optional[str] = None

AUTO_NEXT = True
ALLOW_EMPTY_BID = False
THINK_DELAY = 0.01


def _loop_time() -> float:
    return asyncio.get_running_loop().time()


def safe_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def phase_of(st: Dict[str, Any]) -> str:
    return str(st.get("phase") or "WAITING")


def current_bidder(st: Dict[str, Any]) -> Optional[int]:
    cb = st.get("current_bidder", None)
    try:
        return int(cb)
    except Exception:
        return None


def players_of(st: Dict[str, Any]) -> List[Dict[str, Any]]:
    ps = st.get("players")
    return ps if isinstance(ps, list) else []


def me_view(st: Dict[str, Any]) -> Dict[str, Any]:
    ps = players_of(st)
    if my_index is None or my_index < 0 or my_index >= len(ps):
        return {}
    v = ps[my_index]
    return v if isinstance(v, dict) else {}


def my_hand(st: Dict[str, Any]) -> List[str]:
    hand = me_view(st).get("hand")
    return [x for x in hand] if isinstance(hand, list) else []


def my_bid_submitted(st: Dict[str, Any]) -> bool:
    return bool(me_view(st).get("bid_submitted", False))


def my_ok_ready(st: Dict[str, Any]) -> bool:
    return bool(me_view(st).get("ok_ready", False))


def offer_set(st: Dict[str, Any]) -> set:
    offer = safe_list(st.get("offer"))
    return set([x for x in offer if isinstance(x, str)])


def sanitize_bid(proposal: List[str], hand: List[str], forbidden: set) -> List[str]:
    tmp = hand[:]
    out: List[str] = []
    for s in proposal:
        if not isinstance(s, str):
            continue
        if s in forbidden:
            continue
        if s in tmp:
            out.append(s)
            tmp.remove(s)
    return out


# DQNモデルによる入札選択
def choose_bid(hand: List[str]) -> List[str]:
    return _policy.choose_bid(
        hand       = hand,
        last_state = last_state,
        my_index   = my_index,
    )


async def _emit_throttled(event: str, payload: Dict[str, Any], min_interval: float = 0.12):
    global _last_emit_ts
    async with _action_lock:
        dt = _loop_time() - _last_emit_ts
        if dt < min_interval:
            await asyncio.sleep(min_interval - dt)
        _last_emit_ts = _loop_time()
        await sio.emit(event, payload)


def _phase_key(st: Dict[str, Any]) -> str:
    ph = phase_of(st)
    r = st.get("round", "?")
    t = st.get("turn", "?")
    if ph == "ROUND_END":
        return f"ROUND_END:r{r}"
    if ph == "RESULT":
        return f"RESULT:r{r}:t{t}"
    return f"{ph}:r{r}:t{t}"


async def do_submit_bid(st: Dict[str, Any], reason: str):
    hand = my_hand(st)
    forbidden = offer_set(st)

    proposal = choose_bid(hand)
    bid = sanitize_bid(proposal, hand, forbidden)

    if (not ALLOW_EMPTY_BID) and (len(bid) == 0) and hand:
        candidates = [x for x in hand if x not in forbidden]
        if candidates:
            bid = [random.choice(candidates)]

    await asyncio.sleep(THINK_DELAY)
    await _emit_throttled("submit_bid", {"room_id": cfg["room"], "stones": bid})
    print(f"[DQN] submit ({reason}) stones={bid}")


async def do_ok_next(st: Dict[str, Any], reason: str):
    global _ok_sent_key
    key = _phase_key(st)
    if _ok_sent_key == key:
        return
    if my_ok_ready(st):
        _ok_sent_key = key
        return

    await asyncio.sleep(THINK_DELAY)
    await _emit_throttled("proceed_phase", {"room_id": cfg["room"]})
    _ok_sent_key = key
    print(f"[DQN] OK/Next ({reason})")


async def brain_loop():
    while True:
        st = last_state
        if st and my_index is not None and my_index >= 0:
            ph = phase_of(st)

            if ph == "BIDDING":
                cb = current_bidder(st)
                if cb == my_index and (not my_bid_submitted(st)):
                    await do_submit_bid(st, reason="brain_loop")

            elif ph in ("RESULT", "ROUND_END"):
                if AUTO_NEXT:
                    await do_ok_next(st, reason="brain_loop")

        await asyncio.sleep(0.10)


@sio.event
async def connect():
    print("[DQN] connected")
    await _emit_throttled(
        "join_room",
        {"room_id": cfg["room"], "player_name": cfg["name"]},
        min_interval=0.0,
    )


@sio.event
async def disconnect():
    print("[DQN] disconnected")


@sio.on("player_assigned")
async def player_assigned(data):
    global my_index
    try:
        my_index = int(data.get("index"))
    except Exception:
        my_index = None
    print("[DQN] assigned index =", my_index)

    # my_index が確定したら policy にも伝える
    _policy.player_index = my_index


@sio.on("state_update")
async def state_update(state):
    global last_state, _ok_sent_key
    last_state = state

    ph = phase_of(state)
    if ph not in ("RESULT", "ROUND_END"):
        _ok_sent_key = None


@sio.on("bid_rejected")
async def bid_rejected(data):
    reason = data.get("reason") or ""
    msg = data.get("message") or reason
    print("[DQN] BID REJECTED:", msg)


async def main():
    global AUTO_NEXT, ALLOW_EMPTY_BID

    ap = argparse.ArgumentParser()
    ap.add_argument("--url",   default="http://127.0.0.1:8765")
    ap.add_argument("--room",  default="room1")
    ap.add_argument("--name",  default="DQN")
    ap.add_argument("--model", default=MODEL_PATH, help="チェックポイントのパス")
    ap.add_argument("--auto-next",    type=int, default=1)
    ap.add_argument("--allow-empty",  type=int, default=0)
    args = ap.parse_args()

    cfg["url"]  = args.url
    cfg["room"] = args.room
    cfg["name"] = args.name

    # コマンドラインでモデルパスを上書き可能
    if args.model != MODEL_PATH:
        _policy.net.load(args.model)

    AUTO_NEXT    = bool(args.auto_next)
    ALLOW_EMPTY_BID = bool(args.allow_empty)

    task_brain = None
    try:
        await sio.connect(cfg["url"], wait_timeout=15)
        task_brain = asyncio.create_task(brain_loop())
        await sio.wait()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        if task_brain:
            task_brain.cancel()
            try:
                await task_brain
            except Exception:
                pass
        try:
            if sio.connected:
                await sio.disconnect()
        except Exception:
            pass
        try:
            eio = getattr(sio, "eio", None)
            if eio is not None and getattr(eio, "connected", False):
                await eio.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    asyncio.run(main())
