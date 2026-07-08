"""
fafnir_env.py
server.py からゲームロジックを抜き出した環境クラス。
強化学習・自己対戦・貪欲法テスト等に使用する。

使い方:
    env = FafnirEnv()
    obs = env.reset()
    done = False
    while not done:
        action = [("red", 1), ("blue", 2)]   # (色, 枚数) のリスト
        obs, reward, done, info = env.step(action)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# Constants  (server.py と同じ値)
# =============================================================================
COLORS: List[str] = ["red", "orange", "yellow", "green", "blue"]  # タイブレーク順（赤が最強）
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
SCORE_TO_WIN = 1000

PENALTY_THRESHOLD = 5  # 同色をこれ以上持つとその色は0点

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
    # 入札履歴（ラウンドごとにリセット）: プレイヤー番号(0/1) -> 色 -> 累積入札枚数
    bid_win_counts: List[Dict[str, int]] = field(
        default_factory=lambda: [{c: 0 for c in [GOLD] + COLORS} for _ in range(2)]
    )
    bid_lose_counts: List[Dict[str, int]] = field(
        default_factory=lambda: [{c: 0 for c in [GOLD] + COLORS} for _ in range(2)]
    )


# =============================================================================
# Bag / deal helpers  (server.py より抜粋)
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
    """
    場に2色以上の宝石が出るまで袋から引き続ける。
    server.py の setup_offer() と同じロジック。
    """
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


def _trash_trigger_color(game: GameState) -> Optional[str]:
    for c in COLORS + [GOLD]:
        if game.trash.get(c, 0) >= TRASH_LIMIT:
            return c
    return None


def _should_force_round_end_by_bag(game: GameState) -> bool:
    return len(game.bag) < 2


def _line_up_trash(game: GameState, stones: List[str]):
    for s in stones:
        game.trash[s] = game.trash.get(s, 0) + 1
    game.trash_pile.extend(stones)


# =============================================================================
# Scoring  (server.py より抜粋)
# =============================================================================
def _rank_colors(game: GameState) -> List[Tuple[str, int]]:
    """
    全プレイヤー手元の色ごと合計枚数でランキング。
    同数の場合は COLORS リストの先頭（赤）が強い。
    """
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

    score = player.stones.count(GOLD)  # 金は常に+1

    for c in COLORS:
        cnt = player.stones.count(c)
        if cnt == 0:
            continue
        if cnt >= PENALTY_THRESHOLD:
            continue  # ペナルティ: 0点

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

    # 入札履歴はラウンドごとにリセットする（直近ラウンドの傾向のみを反映）
    game.bid_win_counts = [{c: 0 for c in [GOLD] + COLORS} for _ in range(2)]
    game.bid_lose_counts = [{c: 0 for c in [GOLD] + COLORS} for _ in range(2)]


# =============================================================================
# Auction resolve  (server.py の resolve_auction() と同じロジック)
# =============================================================================
def _resolve_auction(
    game: GameState,
    bids: List[List[str]],
) -> Optional[int]:
    """
    bids[i] = プレイヤーiが入札した宝石リスト
    戻り値: 勝者インデックス（全員0枚ならNone）
    """
    counts = [len(b) for b in bids]
    max_bid = max(counts) if counts else 0

    if max_bid == 0:
        # 全員0枚: オファーをそのままゴミへ、両者-1
        for p in game.players:
            p.score = max(0, p.score - 1)
        _line_up_trash(game, game.offer)
        game.offer = []
        return None

    candidates = [i for i, c in enumerate(counts) if c == max_bid]
    if len(candidates) == 1:
        winner = candidates[0]
    else:
        # タイブレーク: caretakerは負け
        ct = game.caretaker
        if ct in candidates:
            non_ct = [i for i in candidates if i != ct]
            winner = min(non_ct) if non_ct else ct
        else:
            winner = min(candidates)

    loser = 1 - winner

    # ── 入札履歴の更新（勝敗×色ごとの入札枚数） ──
    for c in bids[winner]:
        game.bid_win_counts[winner][c] = game.bid_win_counts[winner].get(c, 0) + 1
    for c in bids[loser]:
        game.bid_lose_counts[loser][c] = game.bid_lose_counts[loser].get(c, 0) + 1

    # 勝者処理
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

    action: List[str]
        入札する宝石の色リスト（重複あり可）。
        例: ["red", "red", "blue"]
        空リスト [] は0枚入札。

    obs (get_obs で取得):
        プレイヤー視点の観測辞書。詳細は get_obs() を参照。

    reward:
        step() の戻り値。
        [player0のラウンド得点, player1のラウンド得点] を返す。
        ゲーム終了時は別途 info["game_winner"] を確認すること。
    """

    def __init__(self, score_to_win: int = SCORE_TO_WIN):
        self.score_to_win = score_to_win
        self.game: Optional[GameState] = None
        self._pending_bids: List[Optional[List[str]]] = [None, None]

    # ------------------------------------------------------------------
    # reset
    # ------------------------------------------------------------------
    def reset(self) -> Dict[str, Any]:
        """ゲームを初期化して player0 視点の観測を返す。"""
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
        self._pending_bids = [None, None]
        return self.get_obs(0)

    # ------------------------------------------------------------------
    # step
    # ------------------------------------------------------------------
    def step(
        self,
        bids: List[List[str]],
    ) -> Tuple[List[Dict[str, Any]], List[int], bool, Dict[str, Any]]:
        """
        両プレイヤーの入札を同時に受け取り、1ターン進める。

        Parameters
        ----------
        bids : [bid_p0, bid_p1]
            各プレイヤーの入札（色リスト）。
            禁止色（offer に含まれる色）は自動的に除去する。

        Returns
        -------
        obs_list  : [obs_p0, obs_p1]
        rewards   : [reward_p0, reward_p1]  (ラウンド得点。通常ターンは[0,0])
        done      : ゲーム終了フラグ
        info      : 追加情報辞書
        """
        game = self.game
        assert game is not None, "reset() を先に呼んでください"

        forbidden = set(game.offer)
        clean_bids = [
            [s for s in bid if isinstance(s, str) and s not in forbidden and s in game.players[i].stones]
            for i, bid in enumerate(bids)
        ]

        # 手元チェック（multiset）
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

        rewards = [0, 0]
        done = False
        info: Dict[str, Any] = {
            "winner": winner,
            "round": game.round,
            "turn": game.turn,
            "offer": game.last_offer if hasattr(game, "last_offer") else [],
            "round_end": False,
            "game_winner": None,
        }

        # ── ラウンド終了判定 ──────────────────────────────────────────
        round_ended = False
        if _should_force_round_end_by_bag(game) or _is_trash_limit_reached(game):
            ranked, adds = _apply_round_scoring(game)
            rewards = adds
            info["round_end"] = True
            info["ranked"] = ranked
            info["score_adds"] = adds
            info["scores"] = [p.score for p in game.players]
            round_ended = True

            # ゲーム終了チェック
            for i, p in enumerate(game.players):
                if p.score >= self.score_to_win:
                    done = True
                    info["game_winner"] = i
                    game.phase = "GAME_END"
                    return (
                        [self.get_obs(0), self.get_obs(1)],
                        rewards,
                        done,
                        info,
                    )

            # 次のラウンドへ
            game.round += 1
            _reset_for_new_round(game)
            game.phase = "BIDDING"
        else:
            # 通常: 次のオファーをセットアップ
            if not game.offer:
                ok = _setup_offer(game)
                if not ok or _should_force_round_end_by_bag(game):
                    # 袋切れで強制ラウンド終了
                    ranked, adds = _apply_round_scoring(game)
                    rewards = adds
                    info["round_end"] = True
                    info["ranked"] = ranked
                    info["score_adds"] = adds
                    info["scores"] = [p.score for p in game.players]

                    for i, p in enumerate(game.players):
                        if p.score >= self.score_to_win:
                            done = True
                            info["game_winner"] = i
                            game.phase = "GAME_END"
                            return (
                                [self.get_obs(0), self.get_obs(1)],
                                rewards,
                                done,
                                info,
                            )

                    game.round += 1
                    _reset_for_new_round(game)
                    game.phase = "BIDDING"

        return [self.get_obs(0), self.get_obs(1)], rewards, done, info

    # ------------------------------------------------------------------
    # get_obs
    # ------------------------------------------------------------------
    def get_obs(self, player_index: int) -> Dict[str, Any]:
        """
        player_index 視点の観測辞書を返す。
        相手の手元は非公開（hand_count のみ）。
        """
        game = self.game
        assert game is not None

        me = game.players[player_index]
        opp = game.players[1 - player_index]

        return {
            # 自分の情報
            "my_hand": list(me.stones),
            "my_score": me.score,
            # 相手の情報（手元は非公開）
            "opp_hand_count": len(opp.stones),
            "opp_score": opp.score,
            # 場の情報
            "offer": list(game.offer),
            "trash": dict(game.trash),
            "trash_pile": list(game.trash_pile),
            "bag_left": len(game.bag),
            "caretaker": game.caretaker,
            "round": game.round,
            "turn": game.turn,
            "phase": game.phase,
            # 入札履歴（今ラウンド中、勝敗×色ごとの累積入札枚数）
            "bid_win_counts": dict(game.bid_win_counts[player_index]),
            "bid_lose_counts": dict(game.bid_lose_counts[player_index]),
            "opp_bid_win_counts": dict(game.bid_win_counts[1 - player_index]),
            "opp_bid_lose_counts": dict(game.bid_lose_counts[1 - player_index]),
        }

    # ------------------------------------------------------------------
    # get_state_vector  (NN入力用)
    # ------------------------------------------------------------------
    def get_state_vector(self, player_index: int) -> List[float]:
        """
        観測を固定長の数値ベクトルに変換する。
        強化学習のネットワーク入力として使用する。

        次元構成:
          自分の手元 (色ごと枚数)  : 6次元 (GOLD + 5色)
          相手の手元 (合計枚数のみ) : 1次元
          捨て場 (色ごと枚数)       : 6次元
          現在のオファー (ワンホット): 6次元 (出現した色を1)
          自分のスコア              : 1次元
          相手のスコア              : 1次元
          ラウンド数                : 1次元
          ケアテーカーが自分か       : 1次元
                                    小計: 23次元
          入札履歴 (今ラウンド中、勝敗×色ごとの累積入札枚数):
            自分が勝利した入札 (色ごと合計) : 6次元
            自分が敗北した入札 (色ごと合計) : 6次元
            相手が勝利した入札 (色ごと合計) : 6次元
            相手が敗北した入札 (色ごと合計) : 6次元
                                    小計: 24次元
        合計: 47次元
        """
        obs = self.get_obs(player_index)
        all_colors = [GOLD] + COLORS

        def count_colors(stones: List[str]) -> List[float]:
            return [float(stones.count(c)) for c in all_colors]

        # 自分の手元
        my_vec = count_colors(obs["my_hand"])

        # 相手の手元合計
        opp_vec = [float(obs["opp_hand_count"])]

        # 捨て場
        trash_vec = [float(obs["trash"].get(c, 0)) for c in all_colors]

        # オファー（どの色が出ているか）
        offer_set = set(obs["offer"])
        offer_vec = [1.0 if c in offer_set else 0.0 for c in all_colors]

        # スコア・メタ情報
        meta_vec = [
            float(obs["my_score"]),
            float(obs["opp_score"]),
            float(obs["round"]),
            1.0 if obs["caretaker"] == player_index else 0.0,
        ]

        # 入札履歴（勝敗×色ごとの累積入札枚数、今ラウンド中のみ）
        history_self_win = [float(obs["bid_win_counts"].get(c, 0)) for c in all_colors]
        history_self_lose = [float(obs["bid_lose_counts"].get(c, 0)) for c in all_colors]
        history_opp_win = [float(obs["opp_bid_win_counts"].get(c, 0)) for c in all_colors]
        history_opp_lose = [float(obs["opp_bid_lose_counts"].get(c, 0)) for c in all_colors]

        return (
            my_vec + opp_vec + trash_vec + offer_vec + meta_vec
            + history_self_win + history_self_lose + history_opp_win + history_opp_lose
        )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------
    def render(self):
        """簡易テキスト表示（デバッグ用）。"""
        g = self.game
        if g is None:
            print("[FafnirEnv] not initialized")
            return
        print(f"=== Round {g.round}  Turn {g.turn}  Caretaker: P{g.caretaker} ===")
        for i, p in enumerate(g.players):
            hand_summary = {c: p.stones.count(c) for c in [GOLD] + COLORS if p.stones.count(c) > 0}
            print(f"  P{i} {p.name}: score={p.score}  hand={hand_summary}")
        print(f"  Offer: {g.offer}")
        print(f"  Trash: { {k: v for k, v in g.trash.items() if v > 0} }")
        print(f"  Bag left: {len(g.bag)}")


# =============================================================================
# 動作確認用: 貪欲法ボット同士で1ゲーム
# =============================================================================
if __name__ == "__main__":
    import collections

    def greedy_bid(obs: Dict[str, Any]) -> List[str]:
        """
        簡単な貪欲法: -1点の色を1枚だけ入札する。
        オファーの色は除外。
        """
        hand = obs["my_hand"]
        trash = obs["trash"]
        offer_set = set(obs["offer"])

        # 捨て場の観測から色ランクを推定
        non_gold_trash = {c: trash.get(c, 0) for c in COLORS}
        ranked = sorted(non_gold_trash, key=lambda c: (-non_gold_trash[c], COLORS.index(c)))
        first  = ranked[0] if ranked else None
        second = ranked[1] if len(ranked) > 1 else None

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

        # 捨てやすい順にソートし、-1点の宝石を1枚だけ出す
        candidates = [g for g in hand if g not in offer_set]
        candidates.sort(key=lambda g: (hold_value(g), COLORS.index(g) if g in COLORS else -1))
        return [candidates[0]] if candidates else []

    env = FafnirEnv()
    done = False
    step_count = 0

    env.reset()
    obs_list = [env.get_obs(0), env.get_obs(1)]

    while not done:
        bids = [greedy_bid(obs_list[i]) for i in range(2)]
        obs_list_new, rewards, done, info = env.step(bids)
        obs_list = obs_list_new
        step_count += 1

        if info["round_end"]:
            print(f"[Round {info['round']-1} End] scores={info['scores']}  adds={info['score_adds']}")

    print(f"\nGame over after {step_count} steps. Winner: P{info['game_winner']}")
    print(f"Final scores: P0={env.game.players[0].score}  P1={env.game.players[1].score}")