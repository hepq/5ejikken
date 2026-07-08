# clients/ai_bot.py
# ============================================================
# AI Bot "Hydra" - 最強入札戦略実装
#
# 戦略の核心:
#   1. 限界EV（Marginal EV）計算 - 1枚追加した場合の価値変化
#   2. 相手手札トラッキング（入札履歴・サイレント追跡）
#   3. 保有枚数に応じた動的1位確率モデル
#   4. 点差・ゲーム進行に応じた動的リスク調整
#   5. ゴミ処理最優先 + 最小コスト入札
# ============================================================

import asyncio
import argparse
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

import socketio

sio = socketio.AsyncClient(reconnection=True)

cfg = {"room": "room1", "name": "AI_Hydra", "url": "http://127.0.0.1:8765"}

my_index: Optional[int] = None
last_state: Optional[Dict[str, Any]] = None

_action_lock = asyncio.Lock()
_last_emit_ts = 0.0

_ok_sent_key: Optional[str] = None
_last_processed_turn: Optional[str] = None
_last_round_id: Any = None

AUTO_NEXT = True
ALLOW_EMPTY_BID = False
THINK_DELAY = 0.05

# ============================================================
# グローバル追跡データ
# ============================================================

# 各プレイヤーの入札履歴（色→累積入札数）
opponent_bid_history: Dict[int, Counter] = defaultdict(Counter)
# 各プレイヤーが出さなかったターン数（色→カウント）
opponent_silent_turns: Dict[int, Counter] = defaultdict(Counter)
# 観察済みの全入札石（捨て場推定用）
observed_discards: List[str] = []
# ターンカウント
turn_counter: int = 0


# ============================================================
# ユーティリティ
# ============================================================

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
    return list(hand) if isinstance(hand, list) else []


def my_bid_submitted(st: Dict[str, Any]) -> bool:
    return bool(me_view(st).get("bid_submitted", False))


def my_ok_ready(st: Dict[str, Any]) -> bool:
    return bool(me_view(st).get("ok_ready", False))


def offer_set(st: Dict[str, Any]) -> set:
    offer = safe_list(st.get("offer"))
    return set(x for x in offer if isinstance(x, str))


def is_gold(c: str) -> bool:
    return "gold" in c.lower() or "金" in c


def num_players(st: Dict[str, Any]) -> int:
    return max(1, len(players_of(st)))


def all_scores(st: Dict[str, Any]) -> List[int]:
    return [int(p.get("score", 0)) for p in players_of(st)]


# ============================================================
# ゲーム圧力（リスク許容度）の計算
# ============================================================

def compute_game_pressure(st: Dict[str, Any]) -> float:
    """
    現在の点差から、入札の積極度を返す。
    1.0=標準、<1.0=守り（リード時）、>1.0=攻め（ビハインド時）
    """
    scores = all_scores(st)
    if not scores or my_index is None or my_index >= len(scores):
        return 1.0

    my_s = scores[my_index]
    others = [s for i, s in enumerate(scores) if i != my_index]
    if not others:
        return 1.0

    best_opponent = max(others)
    diff = my_s - best_opponent  # 正 = リード、負 = ビハインド

    if diff > 100:
        return 0.60   # 大量リード → 超守り
    elif diff > 50:
        return 0.75   # リード → 守り
    elif diff > 20:
        return 0.90   # 小リード → やや守り
    elif diff > -20:
        return 1.00   # 拮抗 → 標準
    elif diff > -50:
        return 1.15   # 小ビハインド → やや攻め
    elif diff > -100:
        return 1.35   # ビハインド → 攻め
    else:
        return 1.60   # 大量ビハインド → 超攻め


# ============================================================
# 相手の色競合圧力を推定
# ============================================================

def estimate_opponent_color_pressure(color: str) -> float:
    """
    ある色について、相手からの競争圧力を推定。
    0.0=圧力なし 〜 1.0=激しい競争

    ロジック:
    - 「この色を長く出していない相手」= 手元に貯め込んでいる可能性が高い
    - 逆に「よく出している相手」= 手元に少ない可能性が高い
    """
    if my_index is None:
        return 0.3

    pressures = []
    for pid, silent in opponent_silent_turns.items():
        if pid == my_index:
            continue
        silent_count = silent.get(color, 0)
        bid_count = opponent_bid_history[pid].get(color, 0)
        all_bids = sum(opponent_bid_history[pid].values())
        total_turns = max(1, silent_count + bid_count)

        # サイレント率が高い = 貯め込み確率が高い
        silent_ratio = silent_count / total_turns
        # 出した数が少ない = まだ手元にある可能性
        bid_ratio = bid_count / max(1, all_bids)
        hoard_prob = silent_ratio * 0.7 + (1 - min(1.0, bid_ratio * 3)) * 0.3
        pressures.append(min(1.0, hoard_prob))

    return max(pressures) if pressures else 0.3


# ============================================================
# 色ごとの1石あたりのEVを計算（保有枚数ベースの動的モデル）
# ============================================================

def compute_dominance_prob(count: int, pressure: float) -> float:
    """
    保有枚数と競合圧力から、1位になれる確率を計算。
    """
    if count == 0:
        return 0.0

    # 基本の1位確率（保有枚数が多いほど高い）
    if count == 1:
        base = 0.30
    elif count == 2:
        base = 0.50
    elif count == 3:
        base = 0.68
    elif count == 4:
        base = 0.78
    else:
        base = min(0.92, 0.78 + (count - 4) * 0.04)

    # 競合圧力で補正（圧力が高いほど1位確率が下がる）
    adjusted = base * (1.0 - pressure * 0.5)
    return max(0.02, min(0.96, adjusted))


def compute_color_ev(color: str, count: int,
                     discard_counts: Counter,
                     st: Dict[str, Any]) -> float:
    """
    ある色を count 枚持っている場合の総合期待値。

    スコアモデル（宝石競りゲームの一般的な想定）:
    - 1位: +3点
    - 2位: +1点
    - それ以外: -1点
    - 金: 1枚あたり +2点（固定）
    """
    if is_gold(color):
        return count * 2.0

    if count == 0:
        return 0.0

    n_players = num_players(st)
    discarded = discard_counts.get(color, 0)
    pressure = estimate_opponent_color_pressure(color)

    # 捨て場に多い = 市場枯渇 = 競合が少ない
    if discarded >= 5:
        pressure = pressure * 0.5  # 枯渇色は競合が弱い
    elif discarded >= 3:
        pressure = pressure * 0.7

    dom_prob = compute_dominance_prob(count, pressure)
    second_prob = min(0.35, (1 - dom_prob) * (1.2 / max(1, n_players - 1)))
    lose_prob = max(0.0, 1.0 - dom_prob - second_prob)

    ev = dom_prob * 3.0 + second_prob * 1.0 + lose_prob * (-1.0)
    return ev


def compute_marginal_ev(color: str, current_count: int,
                        discard_counts: Counter,
                        st: Dict[str, Any]) -> float:
    """
    この色を1枚追加で取得した場合の「EV増加量（限界EV）」を計算。
    場の価値評価に使う。
    """
    before = compute_color_ev(color, current_count, discard_counts, st)
    after = compute_color_ev(color, current_count + 1, discard_counts, st)
    return after - before


# ============================================================
# 場（offer）の取得価値を計算
# ============================================================

def compute_offer_value(hand: List[str], offer: List[str],
                        discard_counts: Counter,
                        st: Dict[str, Any]) -> float:
    """
    「今の場を取った場合」のEV増加量の合計を計算。

    重要: 同じ色が複数ある場合は累積して計算する
    （1枚目より2枚目の方がEV増加は小さくなりうる）
    """
    # 現在の手札カウント（累積計算のため可変コピーを使う）
    running_counts = Counter(hand)
    total_gain = 0.0

    for stone in offer:
        current_count = running_counts.get(stone, 0)
        marginal = compute_marginal_ev(stone, current_count, discard_counts, st)
        total_gain += marginal
        # 次の石の計算のためにカウントを増やす
        running_counts[stone] = current_count + 1

    return total_gain


# ============================================================
# 入札石の選択（核心アルゴリズム）
# ============================================================

def select_bid_stones(hand: List[str],
                      offer: List[str],
                      discard_counts: Counter,
                      st: Dict[str, Any],
                      offer_value: float,
                      forbidden: set,
                      game_pressure: float) -> List[str]:
    """
    最適な入札石のリストを選択する。

    判断フロー:
    1. 場の価値がゼロ以下なら即パス
    2. ゴミ石（負のEV石）を全部積む
    3. ゴミ投棄で場の価値を超えられるなら全ゴミ投入
    4. ゴミが足りない場合 → 最小限のKeeperを追加
    5. 金は絶対に出さない

    game_pressure > 1.0 → より積極的に入札
    game_pressure < 1.0 → より慎重に入札
    """
    my_counts = Counter(hand)
    valid = [s for s in hand if s not in forbidden]
    if not valid:
        return []

    # 場の価値がゼロ以下なら考慮しない（ただし圧力が高い場合は少し例外）
    if offer_value <= 0 and game_pressure < 1.3:
        return []

    # 各石のEV（1石あたり）を計算
    def stone_value(s: str) -> float:
        """この石を1枚「出すこと」のコスト（失うEV）"""
        count = my_counts.get(s, 1)
        total_ev = compute_color_ev(s, count, discard_counts, st)
        # 1枚出すコスト = 出したことで減るEV
        ev_after = compute_color_ev(s, count - 1, discard_counts, st)
        return total_ev - ev_after  # 正 = 出すと損する（Keeper）

    # 金は絶対に出さない
    valid_no_gold = [s for s in valid if not is_gold(s)]
    if not valid_no_gold:
        return []

    # ゴミ石 vs Keeper に分類
    # ゴミ: 出すことのコストが 0.5 未満（ほぼ損しない）
    # Keeper: 出すことのコストが 0.5 以上（明らかに損する）
    KEEPER_THRESHOLD = 0.5 * game_pressure  # 圧力が高いほど閾値を下げる（攻め）

    stones_with_cost = [(s, stone_value(s)) for s in valid_no_gold]
    trash_stones = [(s, c) for s, c in stones_with_cost if c < KEEPER_THRESHOLD]
    keeper_stones = [(s, c) for s, c in stones_with_cost if c >= KEEPER_THRESHOLD]

    # コスト昇順でソート（低いコストから使う）
    trash_stones.sort(key=lambda x: x[1])
    keeper_stones.sort(key=lambda x: x[1])

    bid = []
    accumulated_cost = 0.0
    target = max(0.1, offer_value)

    # Phase 1: ゴミを全部積む
    # ゴミを出すことで「ゴミのマイナスEV回避」という利得がある
    trash_ev_gain = sum(max(0, -c) for _, c in trash_stones)

    if offer_value + trash_ev_gain > 0.0:
        # ゴミを出すことで全体がプラスになる → 全ゴミ投入
        bid = [s for s, _ in trash_stones]
        accumulated_cost = 0.0  # ゴミコストはゼロ扱い（出すほど得）
    else:
        # 場の価値が負でゴミも少ない → パス
        if offer_value <= 0:
            return []

    # Phase 2: 必要ならKeeperを最小限追加
    # 「ゴミがなく、場が高価値」または「ゴミだけでは場の価値に見合わない」場合
    remaining_budget = target - accumulated_cost
    if remaining_budget > 0.5 and keeper_stones:
        for stone, cost in keeper_stones:
            # Keeperのコストが残り予算の70%以内なら追加
            if cost < remaining_budget * 0.70:
                bid.append(stone)
                accumulated_cost += cost
                remaining_budget -= cost
            else:
                break  # これ以上は損すぎる

    # Phase 3: 場が超高価値（3.0以上）なら追加の余地を確認
    if offer_value >= 3.0 and keeper_stones:
        for stone, cost in keeper_stones:
            if stone not in bid and cost < offer_value * 0.4:
                bid.append(stone)

    return bid


# ============================================================
# 緊急入札（空入札回避）
# ============================================================

def emergency_bid(hand: List[str], forbidden: set,
                  discard_counts: Counter, st: Dict[str, Any]) -> List[str]:
    """
    ALLOW_EMPTY_BID=False の場合の最終手段。
    最もEVの低い非ゴールド石を1枚出す。
    """
    my_counts = Counter(hand)
    candidates = [s for s in hand if s not in forbidden and not is_gold(s)]
    if not candidates:
        candidates = [s for s in hand if s not in forbidden]
    if not candidates:
        return []

    # EVの低い石を優先（ゴミから出す）
    def total_ev(s: str) -> float:
        return compute_color_ev(s, my_counts.get(s, 1), discard_counts, st)

    candidates.sort(key=total_ev)
    return [candidates[0]]


# ============================================================
# メイン入札ロジック
# ============================================================

def smart_bid(hand: List[str], forbidden: set, st: Dict[str, Any]) -> List[str]:
    """
    Hydra のメイン入札決定関数。
    全戦略を統合して最適な入札石を返す。
    """
    if not hand:
        return []

    # 捨て場データ
    discard_pile = safe_list(st.get("discard_pile", []))
    if not discard_pile:
        discard_pile = observed_discards
    discard_counts = Counter(discard_pile)

    offer = safe_list(st.get("offer", []))

    # ゲーム圧力（点差ベース）
    pressure = compute_game_pressure(st)

    # 場の価値計算（限界EV積算）
    offer_value = compute_offer_value(hand, offer, discard_counts, st)

    # デバッグ情報
    my_counts = Counter(hand)
    color_evs = {
        c: compute_color_ev(c, cnt, discard_counts, st)
        for c, cnt in my_counts.items()
    }
    print(f"[Hydra] offer={offer} offer_value={offer_value:.2f} "
          f"pressure={pressure:.2f}")
    print(f"[Hydra] hand_ev={{{', '.join(f'{c}:{v:.1f}' for c,v in color_evs.items())}}}")

    # 入札石の選択
    bid = select_bid_stones(
        hand, offer, discard_counts, st,
        offer_value, forbidden, pressure
    )

    return bid


# ============================================================
# 通信・タイミング制御
# ============================================================

async def _emit_throttled(event: str, payload: Dict[str, Any],
                          min_interval: float = 0.12):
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

    # 空入札が許可されていないルールの緊急回避
    if (not ALLOW_EMPTY_BID) and (len(bid) == 0) and hand:
        discard_pile = safe_list(st.get("discard_pile", []))
        discard_counts = Counter(discard_pile or observed_discards)
        bid = emergency_bid(hand, forbidden, discard_counts, st)

    await asyncio.sleep(THINK_DELAY)
    await _emit_throttled("submit_bid",
                          {"room_id": cfg["room"], "stones": bid})
    print(f"[Hydra] submit ({reason}) stones={bid}")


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
    print(f"[Hydra] OK/Next ({reason})")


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


# ============================================================
# SocketIO イベントハンドラ（元コードの構造を完全維持）
# ============================================================

@sio.event
async def connect():
    print("[Hydra] connected")
    await _emit_throttled(
        "join_room",
        {"room_id": cfg["room"], "player_name": cfg["name"]},
        min_interval=0.0,
    )


@sio.event
async def disconnect():
    print("[Hydra] disconnected")


@sio.on("player_assigned")
async def player_assigned(data):
    global my_index
    try:
        my_index = int(data.get("index"))
    except Exception:
        my_index = None
    print("[Hydra] assigned index =", my_index)


@sio.on("state_update")
async def state_update(state):
    global last_state, _ok_sent_key, _last_processed_turn
    global _last_round_id, observed_discards, turn_counter

    last_state = state
    ph = phase_of(state)

    # フェーズが変わったらOKフラグをリセット
    if ph not in ("RESULT", "ROUND_END"):
        _ok_sent_key = None

    # ラウンドが変わったら追跡データをリセット
    current_round_id = state.get("round")
    if current_round_id is not None and current_round_id != _last_round_id:
        observed_discards.clear()
        for pid in list(opponent_silent_turns.keys()):
            opponent_silent_turns[pid].clear()
        for pid in list(opponent_bid_history.keys()):
            opponent_bid_history[pid].clear()
        _last_round_id = current_round_id
        print(f"[Hydra] ラウンドリセット: round={current_round_id}")

    # RESULT フェーズで入札情報を収集・学習
    if ph == "RESULT":
        r = state.get("round", 0)
        t = state.get("turn", 0)
        turn_id = f"{r}-{t}"

        if turn_id != _last_processed_turn:
            _last_processed_turn = turn_id
            turn_counter += 1

            # 全プレイヤーの入札石を収集
            bids = state.get("bids", state.get("previous_bids", {}))
            bidding_pids = set()

            if isinstance(bids, dict):
                for pid_str, stones in bids.items():
                    try:
                        pid = int(pid_str)
                    except Exception:
                        continue
                    stone_list = safe_list(stones)
                    observed_discards.extend(stone_list)
                    opponent_bid_history[pid].update(stone_list)
                    bidding_pids.add(pid)

            elif isinstance(bids, list):
                for b in bids:
                    if not isinstance(b, dict):
                        continue
                    pid = b.get("player_index", b.get("player_id", -1))
                    stone_list = safe_list(b.get("stones", []))
                    try:
                        pid = int(pid)
                    except Exception:
                        continue
                    observed_discards.extend(stone_list)
                    opponent_bid_history[pid].update(stone_list)
                    bidding_pids.add(pid)

            # サイレント追跡:
            # 「全ターンで一度も出していない色」の追跡
            # 注意: 出さなかったことと「持っていない」は別なので慎重に使う
            offer = safe_list(state.get("offer", []))
            hand = my_hand(state)
            all_known_colors = (set(observed_discards) |
                                set(offer) | set(hand))

            n = num_players(state)
            for pid in range(n):
                if pid == my_index:
                    continue
                # このターン出した色
                bid_colors_this_turn = set()
                if isinstance(bids, dict):
                    s = safe_list(bids.get(str(pid), []))
                    bid_colors_this_turn = set(s)
                # 出さなかった色のサイレントカウントを増やす
                for color in all_known_colors:
                    if color not in bid_colors_this_turn:
                        opponent_silent_turns[pid][color] += 1


@sio.on("bid_rejected")
async def bid_rejected(data):
    reason = data.get("reason") or ""
    msg = data.get("message") or reason
    print("[Hydra] BID REJECTED:", msg)


# ============================================================
# エントリポイント
# ============================================================

async def main():
    global AUTO_NEXT, ALLOW_EMPTY_BID, THINK_DELAY

    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--room", default="room1")
    ap.add_argument("--name", default="AI_Hydra")
    ap.add_argument("--auto-next", type=int, default=1)
    ap.add_argument("--allow-empty", type=int, default=0)
    ap.add_argument("--think-delay", type=float, default=0.05)
    args = ap.parse_args()

    cfg["url"] = args.url
    cfg["room"] = args.room
    cfg["name"] = args.name

    AUTO_NEXT = bool(args.auto_next)
    ALLOW_EMPTY_BID = bool(args.allow_empty)
    THINK_DELAY = float(args.think_delay)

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
