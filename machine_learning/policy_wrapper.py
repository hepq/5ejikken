"""
policy_wrapper.py
学習済みモデルを ai_bot.py の choose_bid() に接続する橋渡しモジュール。

使い方:
    ai_bot.py の冒頭で以下を追加するだけ:

        from policy_wrapper import ModelPolicy
        _policy = ModelPolicy("checkpoints/model_iter02000.pt")

    そして choose_bid() を以下に差し替える:

        def choose_bid(hand):
            return _policy.choose_bid(hand, last_state)
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import torch

# fafnir_env / network と同じディレクトリに置く想定
from network import FafnirNet, ALL_COLORS, STATE_DIM


# =============================================================================
# 状態ベクトルへの変換
# （fafnir_env.get_state_vector() と同じロジックを
#   last_state 辞書から直接作る）
# =============================================================================
def _encode_state(
    st:              Dict[str, Any],
    player_index:    int,
    bid_win_counts:  List[Dict[str, int]],
    bid_lose_counts: List[Dict[str, int]],
) -> List[float]:
    """
    ai_bot.py の last_state 辞書から 47 次元の状態ベクトルを作る
    (fafnir_env.get_state_vector() と同じ次元構成)。

    次元構成:
      自分の手元 (色ごと枚数)  : 6次元
      相手の手元 (合計枚数のみ) : 1次元
      捨て場 (色ごと枚数)       : 6次元
      オファー (ワンホット)      : 6次元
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

    bid_win_counts / bid_lose_counts は ModelPolicy が
    last_state の last_result から累積している
    プレイヤーインデックス([p0の辞書, p1の辞書])ごとの色別枚数。
    """
    players = st.get("players") or []
    opp_index = 1 - player_index

    # ── 自分の手元 ──
    my_hand: List[str] = []
    my_score = 0.0
    if player_index < len(players):
        p = players[player_index]
        hand_raw = p.get("hand") or []
        my_hand  = [x for x in hand_raw if isinstance(x, str)]
        my_score = float(p.get("score", 0))

    # ── 相手 ──
    opp_hand_count = 0
    opp_score      = 0.0
    if opp_index < len(players):
        p = players[opp_index]
        opp_hand_count = int(p.get("hand_count", 0))
        opp_score      = float(p.get("score", 0))

    # ── 場の情報 ──
    offer     = [x for x in (st.get("offer") or []) if isinstance(x, str)]
    trash     = st.get("trash") or {}
    caretaker = int(st.get("caretaker", 0))
    round_n   = float(st.get("round", 1))

    # ベクトル化
    def count_colors(stones: List[str]) -> List[float]:
        return [float(stones.count(c)) for c in ALL_COLORS]

    my_vec    = count_colors(my_hand)
    opp_vec   = [float(opp_hand_count)]
    trash_vec = [float(trash.get(c, 0)) for c in ALL_COLORS]
    offer_set = set(offer)
    offer_vec = [1.0 if c in offer_set else 0.0 for c in ALL_COLORS]
    meta_vec  = [
        my_score,
        opp_score,
        round_n,
        1.0 if caretaker == player_index else 0.0,
    ]

    # 入札履歴（勝敗×色ごとの累積入札枚数、今ラウンド中のみ）
    history_self_win  = [float(bid_win_counts[player_index].get(c, 0))  for c in ALL_COLORS]
    history_self_lose = [float(bid_lose_counts[player_index].get(c, 0)) for c in ALL_COLORS]
    history_opp_win   = [float(bid_win_counts[opp_index].get(c, 0))     for c in ALL_COLORS]
    history_opp_lose  = [float(bid_lose_counts[opp_index].get(c, 0))    for c in ALL_COLORS]

    return (
        my_vec + opp_vec + trash_vec + offer_vec + meta_vec
        + history_self_win + history_self_lose + history_opp_win + history_opp_lose
    )


# =============================================================================
# ModelPolicy
# =============================================================================
class ModelPolicy:
    """
    学習済み FafnirNet をラップして choose_bid() 互換の推論を提供する。

    Parameters
    ----------
    model_path   : 学習済みチェックポイントのパス (.pt ファイル)
    deterministic: True → argmax（本番推奨）
                   False → サンプリング（探索あり）
    player_index : ai_bot.py の my_index に対応（デフォルト None で自動取得）
    """

    def __init__(
        self,
        model_path:    str,
        deterministic: bool = True,
        player_index:  Optional[int] = None,
    ):
        self.deterministic = deterministic
        self.player_index  = player_index

        # ── 入札履歴（今ラウンド中、勝敗×色ごとの累積入札枚数）の追跡状態 ──
        # last_state に含まれる last_result（spectator_gui.py が使っているのと
        # 同じフィールド。server.py の build_state() は "player" モードにも
        # last_result を無条件で含めるため、対戦相手にも安全に使える）から
        # 逐次復元する。fafnir_env.py の bid_win_counts/bid_lose_counts と
        # 同じ意味・同じラウンドスコープを持たせる。
        self._history_round:       Optional[Any] = None
        self._last_processed_turn: Optional[Any] = None
        self._bid_win_counts:  List[Dict[str, int]] = [{}, {}]
        self._bid_lose_counts: List[Dict[str, int]] = [{}, {}]

        self.net = FafnirNet()
        if os.path.exists(model_path):
            self.net.load(model_path)
            print(f"[ModelPolicy] モデルをロード: {model_path}")
        else:
            print(f"[ModelPolicy] WARNING: モデルが見つかりません → {model_path}")
            print(f"[ModelPolicy] ランダム重みで動作します")

        self.net.eval()

    def _observe_last_result(self, state: Dict[str, Any]) -> None:
        """
        last_state の last_result を読み、今ラウンド中の
        bid_win_counts / bid_lose_counts を更新する。

        state["turn"] はサーバー側でオークションが解決するたびに
        ゲーム全体を通して単調増加する（ラウンドが変わってもリセットされない）
        カウンタなので、「前回処理した turn と同じなら何もしない」だけで
        二重カウントを防げる。
        逆にこのウォッチマーク自体はラウンド変更時にリセットしない
        （リセットすると、新ラウンド最初の state_update に残っている
        「前ラウンド最後のオークションの last_result」を新ラウンドの
        カウンタに誤って加算してしまうため）。
        """
        round_id = state.get("round")
        if round_id != self._history_round:
            self._history_round = round_id
            self._bid_win_counts  = [{}, {}]
            self._bid_lose_counts = [{}, {}]

        turn_id = state.get("turn")
        if turn_id == self._last_processed_turn:
            return
        self._last_processed_turn = turn_id

        last_result = state.get("last_result") or {}
        winner = last_result.get("winner")
        loser  = last_result.get("loser")
        if winner is None or loser is None:
            return  # 無入札オークション、またはまだ解決していない

        winner_bid = [c for c in (last_result.get("winner_bid") or []) if isinstance(c, str)]
        loser_bid  = [c for c in (last_result.get("loser_bid")  or []) if isinstance(c, str)]

        win_counts = self._bid_win_counts[winner]
        for c in winner_bid:
            win_counts[c] = win_counts.get(c, 0) + 1

        lose_counts = self._bid_lose_counts[loser]
        for c in loser_bid:
            lose_counts[c] = lose_counts.get(c, 0) + 1

    def choose_bid(
        self,
        hand:         List[str],
        last_state:   Optional[Dict[str, Any]],
        my_index:     Optional[int] = None,
    ) -> List[str]:
        """
        ai_bot.py の choose_bid() の代替。

        Parameters
        ----------
        hand       : 自分の手元の宝石リスト（ai_bot.my_hand(st) の結果）
        last_state : ai_bot.last_state（最新のゲーム状態辞書）
        my_index   : ai_bot.my_index（プレイヤーインデックス）

        Returns
        -------
        入札する宝石のリスト  例: ["red", "blue"]
        """
        if not hand or last_state is None:
            return []

        # player_index の決定
        idx = my_index if my_index is not None else (self.player_index or 0)

        # 入札履歴カウンタを最新の last_result まで進める
        self._observe_last_result(last_state)

        # 状態ベクトルの作成
        state_vec = _encode_state(last_state, idx, self._bid_win_counts, self._bid_lose_counts)

        # 禁止色（オファーと同じ色）
        offer = [x for x in (last_state.get("offer") or []) if isinstance(x, str)]

        # ネットワークで推論
        bid, _log_prob, _value = self.net.act(
            state_vec     = state_vec,
            hand          = hand,
            offer         = offer,
            deterministic = self.deterministic,
        )

        return bid
