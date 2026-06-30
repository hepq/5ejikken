# clients/ai_bot.py
import asyncio
import argparse
from collections import Counter
from typing import Any, Dict, List, Optional

import socketio

sio = socketio.AsyncClient(reconnection=True)

cfg = {"room": "room1", "name": "AI_Laplace", "url": "http://127.0.0.1:8765"}

my_index: Optional[int] = None
last_state: Optional[Dict[str, Any]] = None

_action_lock = asyncio.Lock()
_last_emit_ts = 0.0

_ok_sent_key: Optional[str] = None
_last_processed_turn: Optional[str] = None
_last_round_id: Any = None

observed_discards: List[str] = []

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
    return ps[my_index] if isinstance(ps[my_index], dict) else {}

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


# ============ 究極アルゴリズム（Laplace's Demon: 完全情報トラッキング） ============

def is_gold(c: str) -> bool:
    return "gold" in c.lower() or "金" in c

def smart_bid_laplace(hand: List[str], forbidden: set, state: Dict[str, Any]) -> List[str]:
    if not hand:
        return []

    my_counts = Counter(hand)
    discard_pile = safe_list(state.get("discard_pile"))
    if not discard_pile:
        discard_pile = observed_discards
        
    offer_list = safe_list(state.get("offer", []))

    # 1. 見えている全ての石をカウント（これ以外は「相手の手札」か「除外された石」）
    seen_counts = Counter(hand) + Counter(discard_pile) + Counter(offer_list)
    
    # ファフニルの基本総数（各色14個を想定）
    # 自分が8個以上持っていれば、相手はMAXでも6個しか持てないため【数学的勝利確定】となる
    absolute_keepers = set()
    normal_colors = [c for c in seen_counts.keys() if not is_gold(c)]
    
    for c in normal_colors:
        # 自分が半分（7個）以上持っていれば、事実上の勝利確定ライン
        if my_counts[c] >= 7:
            absolute_keepers.add(c)

    # もし絶対勝利ラインに届いていない場合、手札に最も多い2色を暫定Keeperとする
    if len(absolute_keepers) < 2:
        sorted_by_mine = sorted(normal_colors, key=lambda c: my_counts[c], reverse=True)
        for c in sorted_by_mine:
            absolute_keepers.add(c)
            if len(absolute_keepers) >= 2:
                break

    # 2. オファーの真の価値（True EV）を計算
    offer_ev = 0.0
    for c in offer_list:
        if is_gold(c):
            offer_ev += 2.0  # 金は常に強奪
        elif c in absolute_keepers:
            offer_ev += 3.0  # 自分の絶対勝利色も強奪
        else:
            # 自分が支配していない色はすべて毒（マイナス）
            offer_ev -= 1.0

    # 3. 捨てるべきゴミ（Garbage）の選定
    valid_garbage = [c for c in hand if c not in forbidden and not is_gold(c) and c not in absolute_keepers]

    # 4. ラプラスの悪魔の入札ロジック
    if offer_ev > 0:
        if valid_garbage:
            # 【相手のロック状態を推測】
            # 場に出ている色が相手の唯一のゴミだった場合、相手は入札できない
            # 無駄なリソースを吐かず、場の数＋1のゴミを確実に投げつける
            bid_amount = min(len(valid_garbage), len(offer_list) + 1)
            
            # 手札の中で「最も少ない色（相手がたくさん持っている色）」から優先して捨てる
            # これにより、相手のプラス点になりそうな色をゴミとして暴落させる
            valid_garbage.sort(key=lambda c: my_counts[c])
            return valid_garbage[:bid_amount]
        else:
            # ゴミがない場合、Keeperを削ってまで取る価値があるか厳密に判定
            if offer_ev >= 3.0:
                valid_keepers = [c for c in hand if c in absolute_keepers and c not in forbidden]
                if valid_keepers:
                    # Keeperの中で一番多い色（余裕がある色）から1つだけ払う
                    valid_keepers.sort(key=lambda c: my_counts[c], reverse=True)
                    return valid_keepers[:1]
            return []
    else:
        # 【完全なる拒絶】
        # マイナスEVの場には「絶対に参加しない」。1000回戦えば、相手が勝手に入札して自滅していく。
        return []

# ==============================================================================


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

    bid = smart_bid_laplace(hand, forbidden, st)

    # 空入札禁止ルールの緊急回避（一番被害の少ない石を1個だけ出す）
    if (not ALLOW_EMPTY_BID) and (len(bid) == 0) and hand:
        candidates = [x for x in hand if x not in forbidden]
        if candidates:
            my_counts = Counter(hand)
            # 余裕のある石（一番数が多いKeeperなど）、または絶対に要らないゴミを選ぶ
            candidates.sort(key=lambda c: (1000 if is_gold(c) else my_counts[c]))
            bid = [candidates[0]]

    await asyncio.sleep(THINK_DELAY)
    await _emit_throttled("submit_bid", {"room_id": cfg["room"], "stones": bid})
    print(f"[AI] submit ({reason}) stones={bid}")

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
    print(f"[AI] OK/Next ({reason})")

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
    print("[AI] connected")
    await _emit_throttled(
        "join_room",
        {"room_id": cfg["room"], "player_name": cfg["name"]},
        min_interval=0.0,
    )

@sio.event
async def disconnect():
    print("[AI] disconnected")

@sio.on("player_assigned")
async def player_assigned(data):
    global my_index
    try:
        my_index = int(data.get("index"))
    except Exception:
        my_index = None
    print("[AI] assigned index =", my_index)

@sio.on("state_update")
async def state_update(state):
    global last_state, _ok_sent_key, _last_processed_turn, _last_round_id, observed_discards
    last_state = state
    ph = phase_of(state)
    
    if ph not in ("RESULT", "ROUND_END"):
        _ok_sent_key = None

    current_round_id = state.get("round")
    if current_round_id is not None and current_round_id != _last_round_id:
        observed_discards.clear()
        _last_round_id = current_round_id

    if ph == "RESULT":
        r = state.get("round", 0)
        t = state.get("turn", 0)
        turn_id = f"{r}-{t}"
        
        if turn_id != _last_processed_turn:
            _last_processed_turn = turn_id
            bids = state.get("bids", state.get("previous_bids", {}))
            if isinstance(bids, dict):
                for pid, stones in bids.items():
                    observed_discards.extend(safe_list(stones))
            elif isinstance(bids, list):
                for b in bids:
                    if isinstance(b, dict) and "stones" in b:
                        observed_discards.extend(safe_list(b["stones"]))

@sio.on("bid_rejected")
async def bid_rejected(data):
    reason = data.get("reason") or ""
    msg = data.get("message") or reason
    print("[AI] BID REJECTED:", msg)


async def main():
    global AUTO_NEXT, ALLOW_EMPTY_BID, THINK_MIN, THINK_MAX

    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--room", default="room1")
    ap.add_argument("--name", default="AI_Laplace")
    ap.add_argument("--auto-next", type=int, default=1)
    ap.add_argument("--allow-empty", type=int, default=1) 
    ap.add_argument("--think-min", type=float, default=0.05)
    ap.add_argument("--think-max", type=float, default=0.18)
    args = ap.parse_args()

    cfg["url"] = args.url
    cfg["room"] = args.room
    cfg["name"] = args.name

    AUTO_NEXT = bool(args.auto_next)
    ALLOW_EMPTY_BID = bool(args.allow_empty)
    THINK_MIN = float(args.think_min)
    THINK_MAX = float(args.think_max)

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

if __name__ == "__main__":
    asyncio.run(main())