# clients/ai_bot.py
import asyncio
import argparse
import random
from collections import Counter
from typing import Any, Dict, List, Optional

import socketio

sio = socketio.AsyncClient(reconnection=True)

cfg = {"room": "room1", "name": "AI", "url": "http://127.0.0.1:8765"}

my_index: Optional[int] = None
last_state: Optional[Dict[str, Any]] = None

# anti-spam
_action_lock = asyncio.Lock()
_last_emit_ts = 0.0

# OK debounce
_ok_sent_key: Optional[str] = None

# カウンティング用の履歴トラッカー
observed_discards: List[str] = []
_last_processed_turn: Optional[str] = None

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


# ============ 戦略アルゴリズム部分（カウンティング導入） ============

def smart_bid(hand: List[str], forbidden: set, state: Dict[str, Any]) -> List[str]:
    if not hand:
        return []

    # 1. 自分の手札のカウント
    counts = Counter(hand)

    # 2. 捨て札（全体のゴミ）のカウントを取得
    # サーバー状態に discard_pile があればそれを優先し、なければAIが自前で記録した履歴を使う
    discard_pile = safe_list(state.get("discard_pile"))
    if not discard_pile:
        discard_pile = observed_discards
    discard_counts = Counter(discard_pile)

    # 3. 宝石の「保持価値」を評価する関数
    def stone_value(color: str) -> int:
        if "gold" in color.lower() or "金" in color:
            return 1000 + counts[color]
        
        # 【カウンティングによる評価】
        # (自分の所持数 × 2) - (捨て場にある数)
        # 捨て場に多い色ほど全体の残存プールが少なく、マイナス点になる確率が高いため価値が下がる。
        # 逆に自分の手札に多い色は、自分が持ち続ければプラス点に押し上げられる可能性がある。
        return (counts[color] * 2) - discard_counts[color]

    # 価値が低い（＝捨てたい、またはすでに暴落している）順にソート
    unique_colors = sorted(list(counts.keys()), key=stone_value)

    # 4. 場（オファー）の魅力度に応じて入札数を決定
    offer_list = list(forbidden)
    gold_in_offer = any("gold" in x.lower() or "金" in x for x in offer_list)
    
    target_bid_size = len(offer_list) + (1 if gold_in_offer else 0)
    target_bid_size = min(target_bid_size, 3)

    # 5. 価値の低い石から順に入札に回す
    bid = []
    for color in unique_colors:
        if color in forbidden: 
            continue

        available = counts[color]
        for _ in range(available):
            if len(bid) >= target_bid_size:
                break
            bid.append(color)
        
        if len(bid) >= target_bid_size:
            break

    return bid

# ====================================================================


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

    # 新戦略アルゴリズムに state も渡して全体の相場を計算させる
    bid = smart_bid(hand, forbidden, st)

    if (not ALLOW_EMPTY_BID) and (len(bid) == 0) and hand:
        candidates = [x for x in hand if x not in forbidden]
        if candidates:
            counts = Counter(hand)
            # 緊急時も価値の低いものを出す
            candidates.sort(key=lambda c: (1000 if "gold" in c.lower() or "金" in c else counts[c]))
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


# ============ socket handlers ============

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
    global last_state, _ok_sent_key, _last_processed_turn, observed_discards
    last_state = state
    ph = phase_of(state)
    
    if ph not in ("RESULT", "ROUND_END"):
        _ok_sent_key = None

    # 【カウンティング処理】RESULTフェーズで公開された入札（捨て札）を記録する
    if ph == "RESULT":
        r = state.get("round", 0)
        t = state.get("turn", 0)
        turn_id = f"{r}-{t}"
        
        # 同じターンの結果を重複してカウントしないための制御
        if turn_id != _last_processed_turn:
            _last_processed_turn = turn_id
            
            # サーバーのデータ構造を推測して bids を抽出
            bids = state.get("bids", state.get("previous_bids", {}))
            if isinstance(bids, dict):
                for pid, stones in bids.items():
                    observed_discards.extend(safe_list(stones))
            elif isinstance(bids, list):
                for b in bids:
                    if isinstance(b, dict) and "stones" in b:
                        observed_discards.extend(safe_list(b["stones"]))
                        
    # ラウンド終了時にカウントをリセット（次のラウンドに持ち越さない）
    if ph == "ROUND_END" or (ph == "WAITING" and len(observed_discards) > 0):
        # 注意: 次のラウンド開始時に完全にリセットするロジック
        if ph == "WAITING": 
            observed_discards.clear()


@sio.on("bid_rejected")
async def bid_rejected(data):
    reason = data.get("reason") or ""
    msg = data.get("message") or reason
    print("[AI] BID REJECTED:", msg)


# ============ main ============

async def main():
    global AUTO_NEXT, ALLOW_EMPTY_BID, THINK_MIN, THINK_MAX

    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--room", default="room1")
    ap.add_argument("--name", default="AI")

    ap.add_argument("--auto-next", type=int, default=1)
    ap.add_argument("--allow-empty", type=int, default=0)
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