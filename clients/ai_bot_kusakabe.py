# clients/ai_bot.py

import asyncio
import argparse
import random
import traceback
from collections import defaultdict, Counter
from typing import Any, Dict, List, Optional

import socketio

sio = socketio.AsyncClient(reconnection=True)

cfg = {
    "room": "room1",
    "name": "AI",
    "url": "http://127.0.0.1:8765"
}

my_index: Optional[int] = None
last_state: Optional[Dict[str, Any]] = None

# anti-spam
_action_lock = asyncio.Lock()
_last_emit_ts = 0.0

# debounce
_ok_sent_key: Optional[str] = None

AUTO_NEXT = True
ALLOW_EMPTY_BID = True

THINK_MIN = 0.05
THINK_MAX = 0.18

COLORS = ["red", "orange", "yellow", "green", "blue"]
GOLD = "gold"

ISAMI_THRESHOLD = 5

# 学習用
observed_discards: List[str] = []
_last_processed_turn: Optional[str] = None
opponent_bid_sizes: List[int] = []


# =========================================
# 長期学習
# =========================================

class GameMemory:
    def __init__(self):
        self.history_trash = defaultdict(int)
        self.last_learned_round = -1

    def update_round_stats(self, st: Dict[str, Any]):
        r = st.get("round")

        if r is None:
            return

        if r == self.last_learned_round:
            return

        raw_trash = st.get("trash", {})

        if isinstance(raw_trash, dict):
            for c, n in raw_trash.items():
                if c in COLORS:
                    self.history_trash[c] += int(n)

        elif isinstance(raw_trash, list):
            for x in raw_trash:
                if x in COLORS:
                    self.history_trash[x] += 1

        self.last_learned_round = r

        print("[AI] learned trash =", dict(self.history_trash))

    def rarity(self, color: str) -> float:
        total = sum(self.history_trash.values()) + 1
        return self.history_trash.get(color, 0) / total


memory = GameMemory()


# =========================================
# helper
# =========================================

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

    if my_index is None:
        return {}

    if my_index < 0 or my_index >= len(ps):
        return {}

    v = ps[my_index]

    return v if isinstance(v, dict) else {}


def my_hand(st: Dict[str, Any]) -> List[str]:
    hand = me_view(st).get("hand")

    if not isinstance(hand, list):
        return []

    return [x for x in hand if isinstance(x, str)]


def my_bid_submitted(st: Dict[str, Any]) -> bool:
    return bool(me_view(st).get("bid_submitted", False))


def my_ok_ready(st: Dict[str, Any]) -> bool:
    return bool(me_view(st).get("ok_ready", False))


def offer_set(st: Dict[str, Any]) -> set:
    offer = safe_list(st.get("offer"))
    return set([x for x in offer if isinstance(x, str)])


def parse_trash(st: Dict[str, Any]) -> Dict[str, int]:
    raw = st.get("trash", {})

    if isinstance(raw, dict):
        return {str(k): int(v) for k, v in raw.items()}

    if isinstance(raw, list):
        cnt = defaultdict(int)

        for x in raw:
            if isinstance(x, str):
                cnt[x] += 1

        return dict(cnt)

    return {c: 0 for c in COLORS}


def sanitize_bid(
    proposal: List[str],
    hand: List[str],
    forbidden: set
) -> List[str]:

    tmp = hand[:]
    out = []

    for s in proposal:

        if not isinstance(s, str):
            continue

        if s in forbidden:
            continue

        if s in tmp:
            out.append(s)
            tmp.remove(s)

    return out


# =========================================
# 相手分析
# =========================================

def estimate_opponent_aggression() -> float:

    if not opponent_bid_sizes:
        return 1.5

    recent = opponent_bid_sizes[-10:]

    return sum(recent) / len(recent)


def round_end_pressure(st: Dict[str, Any]) -> bool:

    trash = parse_trash(st)

    if not trash:
        return False

    n = len(players_of(st))

    threshold = 6 if n <= 2 else 7 if n == 3 else 8

    mx = max(trash.values()) if trash else 0

    return mx >= threshold - 2


# =========================================
# 色評価
# =========================================

def color_score(
    color: str,
    st: Dict[str, Any],
    hand_cnt: Dict[str, int]
) -> float:

    if color == GOLD:
        return 999.0

    trash = parse_trash(st)

    my_cnt = hand_cnt.get(color, 0)

    trash_cnt = trash.get(color, 0)

    rarity = memory.rarity(color)

    score = (
        my_cnt * 3.0
        - trash_cnt * 1.7
        - rarity * 3.0
    )

    # 3枚超えは危険
    if my_cnt >= 3:
        score -= (my_cnt - 2) * 3.5

    return score


def offer_value(
    st: Dict[str, Any],
    hand_cnt: Dict[str, int]
) -> float:

    offer = safe_list(st.get("offer"))

    total = 0.0

    for s in offer:

        if not isinstance(s, str):
            continue

        if s == GOLD:
            total += 1.5
            continue

        total += color_score(s, st, hand_cnt) + 4.0

    return total


# =========================================
# AI 本体
# =========================================

def choose_bid_smart(
    hand: List[str],
    st: Dict[str, Any]
) -> List[str]:

    if not hand:
        return []

    forbidden = offer_set(st)

    available = [
        s for s in hand
        if s not in forbidden
    ]

    if not available:
        return []

    hand_cnt = Counter(hand)

    near_end = round_end_pressure(st)

    ov = offer_value(st, hand_cnt)

    opp_aggr = estimate_opponent_aggression()

    # =========================
    # 入札枚数
    # =========================

    if ov <= 1:
        target = 0

    elif ov <= 4:
        target = 1

    elif ov <= 8:
        target = 2

    else:
        target = 3

    # 相手が強気
    if opp_aggr >= 2.5 and ov >= 4:
        target += 1

    # 終盤
    if near_end and ov >= 3:
        target += 1

    target = min(target, 5)

    # =========================
    # 終盤危険石処分
    # =========================

    if near_end:

        forced = []

        for c in COLORS:

            cnt = hand_cnt.get(c, 0)

            if 3 <= cnt <= 5:

                forced.extend(
                    [c] * min(cnt, available.count(c))
                )

        forced = sanitize_bid(
            forced,
            hand,
            forbidden
        )

        forced = [
            x for x in forced
            if x != GOLD
        ]

        if forced:
            return forced[:max(1, target)]

    # =========================
    # 通常入札
    # =========================

    def discard_key(s: str):

        if s == GOLD:
            return 999999

        return color_score(
            s,
            st,
            hand_cnt
        )

    candidates = sorted(
        available,
        key=discard_key
    )

    bid = []

    for s in candidates:

        if len(bid) >= target:
            break

        if s == GOLD:

            # 金は原則温存
            if near_end and ov >= 10:
                bid.append(s)

            continue

        cnt = hand_cnt.get(s, 0)

        # 1〜2枚の良石は温存
        if cnt <= 2:

            sc = color_score(
                s,
                st,
                hand_cnt
            )

            if sc >= 2 and ov <= 4:
                continue

        bid.append(s)

    # パス
    if not bid and ALLOW_EMPTY_BID:
        return []

    # fallback
    if not bid:

        non_gold = [
            x for x in available
            if x != GOLD
        ]

        if non_gold:

            non_gold.sort(
                key=discard_key
            )

            bid = [non_gold[0]]

        else:
            bid = [available[0]]

    return sanitize_bid(
        bid,
        hand,
        forbidden
    )


# =========================================
# 通信
# =========================================

async def _emit_throttled(
    event: str,
    payload: Dict[str, Any],
    min_interval: float = 0.12
):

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


async def do_submit_bid(
    st: Dict[str, Any],
    reason: str
):

    try:

        hand = my_hand(st)

        forbidden = offer_set(st)

        proposal = choose_bid_smart(
            hand,
            st
        )

        bid = sanitize_bid(
            proposal,
            hand,
            forbidden
        )

        delay = random.uniform(
            THINK_MIN,
            THINK_MAX
        )

        await asyncio.sleep(delay)

        print(f"[AI] submit = {bid}")

        await _emit_throttled(
            "submit_bid",
            {
                "room_id": cfg["room"],
                "stones": bid
            }
        )

    except Exception as e:

        print("[AI] submit error =", e)

        traceback.print_exc()


async def do_ok_next(
    st: Dict[str, Any],
    reason: str
):

    try:

        global _ok_sent_key

        key = _phase_key(st)

        if _ok_sent_key == key:
            return

        if my_ok_ready(st):
            _ok_sent_key = key
            return

        delay = random.uniform(
            THINK_MIN,
            THINK_MAX
        )

        await asyncio.sleep(delay)

        await _emit_throttled(
            "proceed_phase",
            {
                "room_id": cfg["room"]
            }
        )

        _ok_sent_key = key

    except Exception as e:

        print("[AI] ok error =", e)

        traceback.print_exc()


# =========================================
# brain
# =========================================

async def brain_loop():

    print("[AI] brain loop started")

    while True:

        try:

            st = last_state

            if st and my_index is not None:

                ph = phase_of(st)

                if ph == "BIDDING":

                    cb = current_bidder(st)

                    if (
                        cb == my_index
                        and
                        (not my_bid_submitted(st))
                    ):

                        await do_submit_bid(
                            st,
                            "brain_loop"
                        )

                elif ph in (
                    "RESULT",
                    "ROUND_END"
                ):

                    if AUTO_NEXT:

                        await do_ok_next(
                            st,
                            "brain_loop"
                        )

        except Exception as e:

            print("[AI] brain error =", e)

            traceback.print_exc()

        await asyncio.sleep(0.10)


# =========================================
# socket handlers
# =========================================

@sio.event
async def connect():

    print("[AI] connected")

    await _emit_throttled(
        "join_room",
        {
            "room_id": cfg["room"],
            "player_name": cfg["name"]
        },
        min_interval=0.0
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

    print("[AI] assigned =", my_index)


@sio.on("state_update")
async def state_update(state):

    global last_state, _ok_sent_key, _last_processed_turn, observed_discards, opponent_bid_sizes

    last_state = state

    ph = phase_of(state)

    if ph not in ("RESULT", "ROUND_END"):
        _ok_sent_key = None

    # 学習
    if ph == "RESULT":

        r = state.get("round", 0)
        t = state.get("turn", 0)

        tid = f"{r}-{t}"

        if tid != _last_processed_turn:

            _last_processed_turn = tid

            bids = state.get(
                "bids",
                state.get("previous_bids", {})
            )

            if isinstance(bids, dict):

                for pid, stones in bids.items():

                    ss = safe_list(stones)

                    observed_discards.extend(ss)

                    if len(ss) > 0:
                        opponent_bid_sizes.append(len(ss))

            elif isinstance(bids, list):

                for b in bids:

                    if (
                        isinstance(b, dict)
                        and
                        "stones" in b
                    ):

                        ss = safe_list(
                            b["stones"]
                        )

                        observed_discards.extend(ss)

                        if len(ss) > 0:
                            opponent_bid_sizes.append(len(ss))

    if ph == "ROUND_END":

        try:
            memory.update_round_stats(state)

        except Exception as e:
            print("[AI] memory error =", e)

    if ph == "WAITING":

        observed_discards.clear()


@sio.on("bid_rejected")
async def bid_rejected(data):

    reason = data.get("reason") or ""
    msg = data.get("message") or reason

    print("[AI] BID REJECTED =", msg)


# =========================================
# main
# =========================================

async def main():

    global AUTO_NEXT, ALLOW_EMPTY_BID, THINK_MIN, THINK_MAX

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--url",
        default="http://127.0.0.1:8765"
    )

    ap.add_argument(
        "--room",
        default="room1"
    )

    ap.add_argument(
        "--name",
        default="AI"
    )

    ap.add_argument(
        "--auto-next",
        type=int,
        default=1
    )

    ap.add_argument(
        "--allow-empty",
        type=int,
        default=1
    )

    ap.add_argument(
        "--think-min",
        type=float,
        default=0.05
    )

    ap.add_argument(
        "--think-max",
        type=float,
        default=0.18
    )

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

        await sio.connect(
            cfg["url"],
            wait_timeout=15
        )

        task_brain = asyncio.create_task(
            brain_loop()
        )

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