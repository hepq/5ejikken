"""
dqn_network.py
ファフニルDQN用のQ-Network定義。

=============================================================================
■ 設計の概要
=============================================================================

【入力】
  machine_learning/fafnir_env.py の get_state_vector() が返す 47次元ベクトル。
  （PPO実装の network.py と同じ入力を使う）

【行動空間】
  network.py の PolicyHead と同じ「色ごとマルチヘッド」方式を採用した
  分岐型Q-Network (Branching DQN)。

  - 各色（GOLD + 5色 = 6色）ごとに「何枚入札するか (0〜MAX_BID_PER_COLOR)」の
    Q値を独立に出力する。
  - 全体の行動価値は各色ヘッドのQ値の和として扱う:
        Q(s, a) = Σ_c Q_c(s, a_c)
  - 和が最大になる行動は「各色ヘッドで独立に argmax」を取れば得られるため、
    組み合わせ爆発（6^6 通りの同時入札）を回避できる。

【マスキング】
  network.py の act() と同じく、
  - オファーに含まれる色（入札禁止色）は 0 枚のみ選択可能
  - 手持ち枚数を超える入札枚数は選択不可
  を Q値マスクで強制する。0枚入札は常に合法なので必ず行動が存在する。

=============================================================================
■ 依存ライブラリ
=============================================================================
  pip install torch
"""

from __future__ import annotations

import os
import random
from typing import List, Tuple

import torch
import torch.nn as nn

# =============================================================================
# Constants  (machine_learning/network.py と同じ値)
# =============================================================================
COLORS = ["red", "orange", "yellow", "green", "blue"]
GOLD = "gold"
ALL_COLORS = [GOLD] + COLORS          # インデックス順: 0=gold,1=red,...,5=blue

STATE_DIM = 47                        # fafnir_env.get_state_vector() の出力次元
MAX_BID_PER_COLOR = 5                 # 1色あたり最大何枚まで入札を考慮するか
NUM_COLORS = len(ALL_COLORS)          # 6
NUM_BID_CLASSES = MAX_BID_PER_COLOR + 1  # 0枚〜5枚 = 6クラス


# =============================================================================
# QNet
# =============================================================================
class QNet(nn.Module):
    """
    分岐型Q-Network。

    構成:
      [Linear → ReLU] × 2 の共有エンコーダ
      → 色ごとに独立した Linear ヘッド（各色の入札枚数ごとのQ値）

    出力: (batch, NUM_COLORS, NUM_BID_CLASSES)
      - 軸1: 色インデックス (0=GOLD, 1=red, ..., 5=blue)
      - 軸2: 入札枚数クラス (0枚〜MAX_BID_PER_COLOR枚) のQ値
    """

    def __init__(self, input_dim: int = STATE_DIM, hidden_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim, NUM_BID_CLASSES)
            for _ in range(NUM_COLORS)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, STATE_DIM)
        戻り値: (batch, NUM_COLORS, NUM_BID_CLASSES)
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        h = self.encoder(x)
        q_list = [head(h) for head in self.heads]      # 各 (batch, NUM_BID_CLASSES)
        return torch.stack(q_list, dim=1)              # (batch, NUM_COLORS, NUM_BID_CLASSES)

    # ------------------------------------------------------------------
    # act()  ε-greedy 行動選択
    # ------------------------------------------------------------------
    @torch.no_grad()
    def act(
        self,
        state_vec: List[float],
        hand: List[str],
        offer: List[str],
        epsilon: float = 0.0,
    ) -> Tuple[List[str], List[int]]:
        """
        状態ベクトルから ε-greedy で入札を選ぶ。

        Parameters
        ----------
        state_vec : get_state_vector() の出力（長さ STATE_DIM）
        hand      : 自分の手元の宝石リスト
        offer     : 場のオファーリスト（入札禁止色の除外に使用）
        epsilon   : ランダム行動を取る確率（0.0 なら常に greedy）

        Returns
        -------
        bid    : 入札する宝石リスト  例: ["red", "red", "gold"]
        action : 各色の入札枚数（長さ NUM_COLORS の int リスト）  学習時に使用
        """
        self.eval()
        forbidden = set(offer)

        # 各色の合法な最大入札枚数
        max_possible = [
            0 if c in forbidden else min(hand.count(c), MAX_BID_PER_COLOR)
            for c in ALL_COLORS
        ]

        if random.random() < epsilon:
            # 探索: 各色ごとに合法な枚数を一様ランダムに選ぶ
            action = [random.randint(0, m) for m in max_possible]
        else:
            # 活用: Q値の和が最大になる行動 = 各色ヘッドで独立に argmax
            x = torch.tensor(state_vec, dtype=torch.float32).unsqueeze(0)
            q = self(x)[0]                                   # (NUM_COLORS, NUM_BID_CLASSES)
            action = [
                int(q[ci, : m + 1].argmax().item())
                for ci, m in enumerate(max_possible)
            ]

        bid: List[str] = []
        for ci, n in enumerate(action):
            bid.extend([ALL_COLORS[ci]] * n)
        return bid, action

    # ------------------------------------------------------------------
    # save / load
    # ------------------------------------------------------------------
    def save(self, path: str):
        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        torch.save(self.state_dict(), path)
        print(f"[QNet] saved → {path}")

    def load(self, path: str, map_location: str = "cpu"):
        self.load_state_dict(torch.load(path, map_location=map_location))
        print(f"[QNet] loaded ← {path}")


# =============================================================================
# 合法行動マスク（バッチ用、学習時のターゲット計算に使用）
# =============================================================================
def batch_legal_mask(
    hand_counts: torch.Tensor,       # (batch, NUM_COLORS)  各色の手持ち枚数
    offer_forbidden: torch.Tensor,   # (batch, NUM_COLORS)  禁止色なら1
) -> torch.Tensor:
    """
    (batch, NUM_COLORS, NUM_BID_CLASSES) の合法行動マスク（合法=True）を作る。
    network.py の evaluate() 内のマスク構築と同じロジック。
    """
    bid_range = torch.arange(NUM_BID_CLASSES).view(1, 1, -1)        # (1, 1, C)
    count_mask = bid_range <= hand_counts.unsqueeze(2)              # (B, 6, C)
    forbid_mask = (bid_range == 0) | (~offer_forbidden.bool().unsqueeze(2))
    return count_mask & forbid_mask


# =============================================================================
# 動作確認
# =============================================================================
if __name__ == "__main__":
    import sys
    ML_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "machine_learning"))
    sys.path.insert(0, ML_DIR)
    from fafnir_env import FafnirEnv

    net = QNet()
    print(net)
    total_params = sum(p.numel() for p in net.parameters())
    print(f"\n総パラメータ数: {total_params:,}")

    dummy = torch.randn(4, STATE_DIM)
    q = net(dummy)
    print(f"\nq.shape = {q.shape}")   # (4, 6, 6)

    env = FafnirEnv()
    env.reset()
    obs = env.get_obs(0)
    sv = env.get_state_vector(0)

    bid, action = net.act(sv, hand=obs["my_hand"], offer=obs["offer"], epsilon=0.1)
    print(f"\nact() テスト:")
    print(f"  bid    = {bid}")
    print(f"  action = {action}")
