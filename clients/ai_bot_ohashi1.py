# clients/ai_bot.py

import asyncio

import argparse

from collections import Counter

from typing import Any, Dict, List, Optional
 
import socketio
 
sio = socketio.AsyncClient(reconnection=True)
 
cfg = {"room": "room1", "name": "AI_Apex", "url": "http://127.0.0.1:8765"}
 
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
 
 
# ============ 最強戦略アルゴリズム（Apex EV Maximizer） ============
 
def get_dynamic_score(c: str, my_counts: Counter, discard_counts: Counter) -> float:

    """現在の情報から、その色が最終的に1位/2位になれるポテンシャルを採点"""

    if "gold" in c.lower() or "金" in c:

        return 100.0  # 金は別格

    # 捨て場に多い＝他人が持っていない＝暴落確定

    if discard_counts[c] >= 3:

        return -10.0

    # 自分の所持数と捨て場の数から支配率を推測

    return (my_counts[c] * 2.0) - (discard_counts[c] * 3.0)
 
 
def smart_bid(hand: List[str], forbidden: set, state: Dict[str, Any]) -> List[str]:

    if not hand:

        return []
 
    my_counts = Counter(hand)

    discard_pile = safe_list(state.get("discard_pile"))

    if not discard_pile:

        discard_pile = observed_discards

    discard_counts = Counter(discard_pile)
 
    # 1. すべての色（手札＋捨て場＋場）のポテンシャルを評価

    all_colors = set(hand + discard_pile + safe_list(state.get("offer", [])))

    scores = {c: get_dynamic_score(c, my_counts, discard_counts) for c in all_colors}
 
    # 2. 手札の保護対象（Keeper）を決定する

    normal_colors = [c for c in scores if not ("gold" in c.lower() or "金" in c)]

    normal_colors.sort(key=lambda c: scores[c], reverse=True)

    keepers = set()

    # 上位2色は「プラス点になる可能性が高い」ため保護対象。ただし既に死んでいる色は除く

    if len(normal_colors) > 0 and scores[normal_colors[0]] > -2.0:

        keepers.add(normal_colors[0])

    if len(normal_colors) > 1 and scores[normal_colors[1]] > -2.0:

        keepers.add(normal_colors[1])
 
    # 3. 期待値（EV）計算用の厳密な価値マッピング

    # 金・Keeper = +1.5点 / それ以外のゴミ = -1.0点

    ev_val = {}

    for c in all_colors:

        if "gold" in c.lower() or "金" in c:

            ev_val[c] = 1.5

        elif c in keepers:

            ev_val[c] = 1.5

        else:

            ev_val[c] = -1.0
 
    # 4. オファー（場）の合計期待値を算出

    offer_list = safe_list(state.get("offer", []))

    offer_ev = sum(ev_val[c] for c in offer_list)
 
    # 5. 入札候補の抽出（禁じられた色を除外）

    valid_stones = [c for c in hand if c not in forbidden]

    valid_trash = [c for c in valid_stones if ev_val[c] == -1.0]

    valid_keepers = [c for c in valid_stones if ev_val[c] == 1.5]
 
    # 6. 【本質】ゴミの最大投棄ロジック

    if valid_trash:

        # ゴミをN個捨てた場合の利益は N * 1.0 (マイナス回避分)

        # つまり、場の価値(offer_ev) + 捨てるゴミの数(len) がプラスなら、全額ベットが最強

        if offer_ev + len(valid_trash) > 0.1:

            return valid_trash  # 持てる限りのゴミを叩きつけて確実に場を（ゴミごと）奪う

        else:

            # 自分が捨てるゴミ以上に、場からゴミを引き取ってしまう場合は「絶対パス」

            return []
 
    # 7. 手札が美しく（Keeperと金のみ）、ゴミがない場合のロジック

    if offer_ev >= 2.0 and valid_keepers:

        # 場が「金2つ」など極めて美味しい場合のみ、Keeperを支払ってでも取りに行く

        # 最も価値の低いKeeperから順番に出す

        valid_keepers.sort(key=lambda c: scores.get(c, 0))

        # 損をしないギリギリの個数だけ入札（offer_ev / 1.5点）

        max_k = int((offer_ev - 0.5) / 1.5)

        if max_k > 0:

            bid_size = min(len(valid_keepers), max_k, max(1, len(offer_list)))

            return valid_keepers[:bid_size]
 
    # それ以外は無駄な出血を避けるためパス

    return []
 
# ===================================================================
 
 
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
 
    bid = smart_bid(hand, forbidden, st)
 
    # 空入札が許可されていないルールの緊急回避（一番価値の低い石を1個だけ出す）

    if (not ALLOW_EMPTY_BID) and (len(bid) == 0) and hand:

        candidates = [x for x in hand if x not in forbidden]

        if candidates:

            my_counts = Counter(hand)

            discard_counts = Counter(observed_discards)

            candidates.sort(key=lambda c: get_dynamic_score(c, my_counts, discard_counts))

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

    ap.add_argument("--name", default="AI_Apex")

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
 