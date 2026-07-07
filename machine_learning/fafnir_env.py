"""
fafnir_env.py
server.py からゲームロジックを抜き出した環境クラス。
強化学習・自己対戦・貪欲法テスト等に使用する。

【状態ベクトルの変更点】
  案B: 勝利入札・敗北入札を分けて別々にカウントし、状態に含める。
  追加次元:
    自分の勝利入札数 (色ごと) : 6次元
    自分の敗北入札数 (色ごと) : 6次元
    相手の勝利入札数 (色ごと) : 6次元
    相手の敗北入札数 (色ごと) : 6次元
  合計追加: 24次元 → 状態ベクトルは 23 + 24 = 47次元
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# Constants  (server.py と同じ値)
# =============================================================================
COLORS: List[str] = ["red", "orange", "yellow", "green", "blue"]
GOLD = "gold"
STONE_COUNT: Dict[str, int] = {
    GOLD: 20,
    "red": 12,
    "orange": 12,
    "yellow": 12,
    "green": 12,
    "blue": 12,
}

TRASH_LIMIT = 6
SEED_TRASH_AT_ROUND_START = 3
POINT_CHIP = 1
SCORE_TO_WIN = 40

PENALTY_THRESHOLD = 5

ALL_COLORS = [GOLD] + COLORS   # インデックス順: 0=gold, 1=red, ..., 5=blue
STATE_DIM = 47                 # 23(既存) + 24(入札履歴)


# =============================================================================
# Internal data models
# =============================================================================
@dataclass
class Player:
    name: str
    stones: List[str] = field(default_factory=list)
    score: int = 0


@dataclass
class GameState:
    players: List[Player]
    caretaker: int = 0
    bag: List[str] = field(default_factory=list)
    trash: Dict[str, int] = field(default_factory=dict)
    trash_pile: List[str] = field(default_factory=list)
    offer: List[str] = field(default_factory=list)
    round: int = 1
    turn: int = 1
    phase: str = "BIDDING"


# =============================================================================
# Bag / deal helpers
# =============================================================================
def _make_bag() -> List[str]:
    bag: List[str] = []
    for color, count in STONE_COUNT.items():
        bag.extend([color] * count)
    random.shuffle(bag)
    return bag


def _init_trash() -> Dict[str, int]:
    return {c: 0 for c in STONE_COUNT}


def _draw_one(bag: List[str]) -> Optional[str]:
    return bag.pop() if bag else None


def _seed_trash(game: GameState, n: int = SEED_TRASH_AT_ROUND_START) -> List[str]:
    seeded: List[str] = []
    for _ in range(n):
        s = _draw_one(game.bag)
        if s is None:
            break
        seeded.append(s)
        game.trash[s] = game.trash.get(s, 0) + 1
        game.trash_pile.append(s)
    return seeded


def _deal_initial_hands(game: GameState):
    for p in game.players:
        p.stones.clear()
    for i, p in enumerate(game.players):
        n = 11 if i == game.caretaker else 10
        for _ in range(n):
            s = _draw_one(game.bag)
            if s is not None:
                p.stones.append(s)


def _setup_offer(game: GameState) -> bool:
    game.offer = []
    if not game.bag:
        return False
    random.shuffle(game.bag)
    stones: List[str] = []
    while True:
        draw_n = min(2, len(game.bag))
        for _ in range(draw_n):
            s = _draw_one(game.bag)
            if s is not None:
                stones.append(s)
        if len(set(stones)) > 1 or not game.bag:
            break
    game.offer = stones
    return bool(game.offer)


# =============================================================================
# Trash / round-end checks
# =============================================================================
def _is_trash_limit_reached(game: GameState) -> bool:
    for c in COLORS + [GOLD]:
        if game.trash.get(c, 0) >= TRASH_LIMIT:
            return True
    return False


def _should_force_round_end_by_bag(game: GameState) -> bool:
    return len(game.bag) < 2


def _line_up_trash(game: GameState, stones: List[str]):
    for s in stones:
        game.trash[s] = game.trash.get(s, 0) + 1
    game.trash_pile.extend(stones)


# =============================================================================
# Scoring
# =============================================================================
def _rank_colors(game: GameState) -> List[Tuple[str, int]]:
    totals = {c: 0 for c in COLORS}
    for p in game.players:
        for s in p.stones:
            if s in COLORS:
                totals[s] += 1
    return sorted(totals.items(), key=lambda x: (-x[1], COLORS.index(x[0])))


def _compute_player_score(game: GameState, player: Player) -> int:
    ranked = _rank_colors(game)
    first  = ranked[0][0] if len(ranked) > 0 else None
    second = ranked[1][0] if len(ranked) > 1 else None

    score = player.stones.count(GOLD)
    for c in COLORS:
        cnt = player.stones.count(c)
        if cnt == 0:
            continue
        if cnt >= PENALTY_THRESHOLD:
            continue
        if c == first:
            score += cnt * 3
        elif c == second:
            score += cnt * 2
        else:
            score += cnt * (-1)
    return score


def _apply_round_scoring(game: GameState) -> Tuple[List[Tuple[str, int]], List[int]]:
    ranked = _rank_colors(game)
    adds = [_compute_player_score(game, p) for p in game.players]
    for p, add in zip(game.players, adds):
        p.score = max(0, p.score + add)
    return ranked, adds


# =============================================================================
# Round reset
# =============================================================================
def _reset_for_new_round(game: GameState):
    game.bag = _make_bag()
    game.trash = _init_trash()
    game.trash_pile.clear()
    game.offer = []
    _deal_initial_hands(game)
    _seed_trash(game, SEED_TRASH_AT_ROUND_START)
    _setup_offer(game)
    game.caretaker = 0


# =============================================================================
# Auction resolve
# =============================================================================
def _resolve_auction(
    game: GameState,
    bids: List[List[str]],
) -> Optional[int]:
    counts = [len(b) for b in bids]
    max_bid = max(counts) if counts else 0

    if max_bid == 0:
        for p in game.players:
            p.score = max(0, p.score - 1)
        _line_up_trash(game, game.offer)
        game.offer = []
        return None

    candidates = [i for i, c in enumerate(counts) if c == max_bid]
    if len(candidates) == 1:
        winner = candidates[0]
    else:
        ct = game.caretaker
        if ct in candidates:
            non_ct = [i for i in candidates if i != ct]
            winner = min(non_ct) if non_ct else ct
        else:
            winner = min(candidates)

    used = bids[winner]
    hand = game.players[winner].stones
    for s in used:
        try:
            hand.remove(s)
        except ValueError:
            pass
    if used:
        _line_up_trash(game, used)

    game.players[winner].stones.extend(game.offer)
    game.players[winner].score += POINT_CHIP
    game.offer = []
    game.caretaker = winner
    return winner


# =============================================================================
# FafnirEnv  (Gym 風インターフェース)
# =============================================================================
class FafnirEnv:
    """
    2人用ファフニル環境。

    【入札履歴の追跡（案B）】
    各プレイヤーについて、ラウンド内で以下を色ごとにカウントする:
      _won_bids[player_i][color]  : 競り勝ったときに入札した枚数の累計
      _lost_bids[player_i][color] : 競り負けたときに入札した枚数の累計

    ラウンドが終わるたびにリセットする。
    """

    def __init__(self, score_to_win: int = SCORE_TO_WIN):
        self.score_to_win = score_to_win
        self.game: Optional[GameState] = None

        # 案B: 勝利入札・敗北入札を別々に追跡
        # _won_bids[i]  = プレイヤーiが競り勝ったターンに使った色ごとの累計枚数
        # _lost_bids[i] = プレイヤーiが競り負けたターンに使った色ごとの累計枚数
        self._won_bids:  List[Counter] = [Counter(), Counter()]
        self._lost_bids: List[Counter] = [Counter(), Counter()]

    # ------------------------------------------------------------------
    # reset
    # ------------------------------------------------------------------
    def reset(self) -> Dict[str, Any]:
        caretaker = random.randint(0, 1)
        players = [Player(name="P0"), Player(name="P1")]
        game = GameState(
            players=players,
            caretaker=caretaker,
            bag=_make_bag(),
            trash=_init_trash(),
        )
        _deal_initial_hands(game)
        _seed_trash(game, SEED_TRASH_AT_ROUND_START)
        _setup_offer(game)
        game.phase = "BIDDING"
        self.game = game
        self._reset_bid_history()
        return self.get_obs(0)

    def _reset_bid_history(self):
        """ラウンド開始時に入札履歴をリセットする。"""
        self._won_bids  = [Counter(), Counter()]
        self._lost_bids = [Counter(), Counter()]

    # ------------------------------------------------------------------
    # step
    # ------------------------------------------------------------------
    def step(
        self,
        bids: List[List[str]],
    ) -> Tuple[List[Dict[str, Any]], List[int], bool, Dict[str, Any]]:
        game = self.game
        assert game is not None, "reset() を先に呼んでください"

        forbidden = set(game.offer)
        clean_bids = [
            [s for s in bid if isinstance(s, str) and s not in forbidden and s in game.players[i].stones]
            for i, bid in enumerate(bids)
        ]

        for i, bid in enumerate(clean_bids):
            tmp = game.players[i].stones[:]
            valid: List[str] = []
            for s in bid:
                if s in tmp:
                    valid.append(s)
                    tmp.remove(s)
            clean_bids[i] = valid

        winner = _resolve_auction(game, clean_bids)
        game.turn += 1

        # ── 入札履歴の更新（案B）────────────────────────────────────
        for i, bid in enumerate(clean_bids):
            if not bid:
                continue
            if winner == i:
                # 競り勝ち → won_bids に加算
                self._won_bids[i].update(bid)
            else:
                # 競り負け（またはno-bid以外）→ lost_bids に加算
                self._lost_bids[i].update(bid)

        rewards = [0, 0]
        done = False
        info: Dict[str, Any] = {
            "winner":     winner,
            "round":      game.round,
            "turn":       game.turn,
            "round_end":  False,
            "game_winner": None,
        }

        # ── ラウンド終了判定 ──────────────────────────────────────────
        if _should_force_round_end_by_bag(game) or _is_trash_limit_reached(game):
            ranked, adds = _apply_round_scoring(game)
            rewards = adds
            info["round_end"]   = True
            info["ranked"]      = ranked
            info["score_adds"]  = adds
            info["scores"]      = [p.score for p in game.players]

            for i, p in enumerate(game.players):
                if p.score >= self.score_to_win:
                    done = True
                    info["game_winner"] = i
                    game.phase = "GAME_END"
                    return [self.get_obs(0), self.get_obs(1)], rewards, done, info

            game.round += 1
            _reset_for_new_round(game)
            self._reset_bid_history()   # ← ラウンドリセット時に履歴もリセット
            game.phase = "BIDDING"

        else:
            if not game.offer:
                ok = _setup_offer(game)
                if not ok or _should_force_round_end_by_bag(game):
                    ranked, adds = _apply_round_scoring(game)
                    rewards = adds
                    info["round_end"]  = True
                    info["ranked"]     = ranked
                    info["score_adds"] = adds
                    info["scores"]     = [p.score for p in game.players]

                    for i, p in enumerate(game.players):
                        if p.score >= self.score_to_win:
                            done = True
                            info["game_winner"] = i
                            game.phase = "GAME_END"
                            return [self.get_obs(0), self.get_obs(1)], rewards, done, info

                    game.round += 1
                    _reset_for_new_round(game)
                    self._reset_bid_history()
                    game.phase = "BIDDING"

        return [self.get_obs(0), self.get_obs(1)], rewards, done, info

    # ------------------------------------------------------------------
    # get_obs
    # ------------------------------------------------------------------
    def get_obs(self, player_index: int) -> Dict[str, Any]:
        game = self.game
        assert game is not None

        me  = game.players[player_index]
        opp = game.players[1 - player_index]

        return {
            "my_hand":       list(me.stones),
            "my_score":      me.score,
            "opp_hand_count": len(opp.stones),
            "opp_score":     opp.score,
            "offer":         list(game.offer),
            "trash":         dict(game.trash),
            "trash_pile":    list(game.trash_pile),
            "bag_left":      len(game.bag),
            "caretaker":     game.caretaker,
            "round":         game.round,
            "turn":          game.turn,
            "phase":         game.phase,
            # 案B: 入札履歴を観測に含める
            "my_won_bids":   dict(self._won_bids[player_index]),
            "my_lost_bids":  dict(self._lost_bids[player_index]),
            "opp_won_bids":  dict(self._won_bids[1 - player_index]),
            "opp_lost_bids": dict(self._lost_bids[1 - player_index]),
        }

    # ------------------------------------------------------------------
    # get_state_vector  (NN入力用・47次元)
    # ------------------------------------------------------------------
    def get_state_vector(self, player_index: int) -> List[float]:
        """
        観測を固定長の数値ベクトルに変換する。

        次元構成:
          【既存 23次元】
          自分の手元 (色ごと枚数)  : 6次元
          相手の手元 (合計枚数のみ) : 1次元
          捨て場 (色ごと枚数)       : 6次元
          オファー (ワンホット)      : 6次元
          自分のスコア              : 1次元
          相手のスコア              : 1次元
          ラウンド数                : 1次元
          ケアテーカーが自分か       : 1次元

          【追加 24次元（案B）】
          自分の勝利入札数 (色ごと) : 6次元
          自分の敗北入札数 (色ごと) : 6次元
          相手の勝利入札数 (色ごと) : 6次元
          相手の敗北入札数 (色ごと) : 6次元

        合計: 47次元
        """
        obs = self.get_obs(player_index)

        def count_colors(stones: List[str]) -> List[float]:
            return [float(stones.count(c)) for c in ALL_COLORS]

        def bid_history_vec(bid_dict: Dict[str, int]) -> List[float]:
            return [float(bid_dict.get(c, 0)) for c in ALL_COLORS]

        # ── 既存 23次元 ──────────────────────────────────────
        my_vec    = count_colors(obs["my_hand"])
        opp_vec   = [float(obs["opp_hand_count"])]
        trash_vec = [float(obs["trash"].get(c, 0)) for c in ALL_COLORS]
        offer_set = set(obs["offer"])
        offer_vec = [1.0 if c in offer_set else 0.0 for c in ALL_COLORS]
        meta_vec  = [
            float(obs["my_score"]),
            float(obs["opp_score"]),
            float(obs["round"]),
            1.0 if obs["caretaker"] == player_index else 0.0,
        ]

        # ── 追加 24次元（案B）────────────────────────────────
        my_won_vec   = bid_history_vec(obs["my_won_bids"])
        my_lost_vec  = bid_history_vec(obs["my_lost_bids"])
        opp_won_vec  = bid_history_vec(obs["opp_won_bids"])
        opp_lost_vec = bid_history_vec(obs["opp_lost_bids"])

        return (
            my_vec + opp_vec + trash_vec + offer_vec + meta_vec
            + my_won_vec + my_lost_vec + opp_won_vec + opp_lost_vec
        )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------
    def render(self):
        g = self.game
        if g is None:
            print("[FafnirEnv] not initialized")
            return
        print(f"=== Round {g.round}  Turn {g.turn}  Caretaker: P{g.caretaker} ===")
        for i, p in enumerate(g.players):
            hand_summary = {c: p.stones.count(c) for c in ALL_COLORS if p.stones.count(c) > 0}
            print(f"  P{i} {p.name}: score={p.score}  hand={hand_summary}")
            print(f"    won_bids ={dict(self._won_bids[i])}")
            print(f"    lost_bids={dict(self._lost_bids[i])}")
        print(f"  Offer: {g.offer}")
        print(f"  Trash: { {k: v for k, v in g.trash.items() if v > 0} }")
        print(f"  Bag left: {len(g.bag)}")


# =============================================================================
# 動作確認
# =============================================================================
if __name__ == "__main__":
    def greedy_bid(obs: Dict[str, Any]) -> List[str]:
        hand      = obs["my_hand"]
        trash     = obs["trash"]
        offer_set = set(obs["offer"])
        non_gold  = {c: trash.get(c, 0) for c in COLORS}
        ranked    = sorted(non_gold, key=lambda c: (-non_gold[c], COLORS.index(c)))
        first     = ranked[0] if ranked else None
        second    = ranked[1] if len(ranked) > 1 else None

        def hold_value(gem: str) -> float:
            if gem == GOLD:
                return 1.0
            cnt = hand.count(gem)
            if cnt >= PENALTY_THRESHOLD:
                return 0.0
            if gem == first:
                return 3.0
            if gem == second:
                return 2.0
            return -1.0

        candidates = [g for g in hand if g not in offer_set]
        candidates.sort(key=lambda g: (hold_value(g), COLORS.index(g) if g in COLORS else -1))
        return [candidates[0]] if candidates else []

    env = FafnirEnv()
    env.reset()
    obs_list = [env.get_obs(0), env.get_obs(1)]
    done = False
    step_count = 0

    while not done:
        bids = [greedy_bid(obs_list[i]) for i in range(2)]
        obs_list, rewards, done, info = env.step(bids)
        step_count += 1

        if info["round_end"]:
            print(f"[Round {info['round'] - 1} End] scores={info['scores']}")
            print(f"  P0 won_bids={dict(env._won_bids[0])}")
            print(f"  P0 lost_bids={dict(env._lost_bids[0])}")

    # 状態ベクトルの次元確認
    sv = env.get_state_vector(0)
    print(f"\n状態ベクトル次元数: {len(sv)}  (期待値: {STATE_DIM})")
    print(f"Game over after {step_count} steps. Winner: P{info['game_winner']}")