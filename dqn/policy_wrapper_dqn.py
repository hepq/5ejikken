"""
policy_wrapper_dqn.py
学習済みDQNモデルを Socket.IO ボット（ai_bot_dqn.py）の choose_bid() に
接続する橋渡しモジュール。

machine_learning/policy_wrapper.py の ModelPolicy に対応するDQN版。
状態エンコード（_encode_state）と入札履歴の追跡（_observe_last_result）は
policy_wrapper.py のものをそのまま再利用し、推論部分だけを
FafnirNet（方策サンプリング）→ QNet（Q値の greedy 選択）に置き換えている。

使い方:
    from policy_wrapper_dqn import DQNPolicy
    _policy = DQNPolicy("checkpoints/dqn_step0200000.pt")

    def choose_bid(hand):
        return _policy.choose_bid(hand, last_state, my_index)
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

# ── machine_learning/ のモジュール（policy_wrapper）を利用する ──
ML_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "machine_learning")
)
sys.path.insert(0, ML_DIR)

from policy_wrapper import ModelPolicy, _encode_state  # noqa: E402

from dqn_network import QNet  # noqa: E402


class DQNPolicy(ModelPolicy):
    """
    学習済み QNet をラップして choose_bid() 互換の推論を提供する。

    ModelPolicy を継承して _observe_last_result()（入札履歴の追跡）を
    そのまま再利用する。__init__ は FafnirNet の代わりに QNet を
    ロードするため、親の __init__ は呼ばずに必要な属性を自前で初期化する。

    Parameters
    ----------
    model_path   : 学習済みチェックポイントのパス (.pt ファイル)
    epsilon      : ランダム行動を混ぜる確率（本番は 0.0 推奨）
    player_index : ai_bot の my_index に対応（デフォルト None で自動取得）
    """

    def __init__(
        self,
        model_path:   str,
        epsilon:      float = 0.0,
        player_index: Optional[int] = None,
    ):
        # 親クラス（ModelPolicy）が _observe_last_result() で使う追跡状態
        self._history_round:       Optional[Any] = None
        self._last_processed_turn: Optional[Any] = None
        self._bid_win_counts:  List[Dict[str, int]] = [{}, {}]
        self._bid_lose_counts: List[Dict[str, int]] = [{}, {}]

        self.epsilon      = epsilon
        self.player_index = player_index

        self.net = QNet()
        if os.path.exists(model_path):
            self.net.load(model_path)
            print(f"[DQNPolicy] モデルをロード: {model_path}")
        else:
            print(f"[DQNPolicy] WARNING: モデルが見つかりません → {model_path}")
            print(f"[DQNPolicy] ランダム重みで動作します")

        self.net.eval()

    def choose_bid(
        self,
        hand:       List[str],
        last_state: Optional[Dict[str, Any]],
        my_index:   Optional[int] = None,
    ) -> List[str]:
        """
        ai_bot の choose_bid() の代替。

        Parameters
        ----------
        hand       : 自分の手元の宝石リスト
        last_state : 最新のゲーム状態辞書（state_update の内容）
        my_index   : プレイヤーインデックス

        Returns
        -------
        入札する宝石のリスト  例: ["red", "blue"]
        """
        if not hand or last_state is None:
            return []

        idx = my_index if my_index is not None else (self.player_index or 0)

        # 入札履歴カウンタを最新の last_result まで進める（ModelPolicy のメソッドを再利用）
        self._observe_last_result(last_state)

        # 47次元の状態ベクトルを作成（policy_wrapper._encode_state を再利用）
        state_vec = _encode_state(last_state, idx, self._bid_win_counts, self._bid_lose_counts)

        offer = [x for x in (last_state.get("offer") or []) if isinstance(x, str)]

        bid, _action = self.net.act(
            state_vec = state_vec,
            hand      = hand,
            offer     = offer,
            epsilon   = self.epsilon,
        )
        return bid
