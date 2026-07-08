"""
network.py
ファフニル強化学習用のニューラルネットワーク定義。

=============================================================================
■ 設計の概要
=============================================================================

【入力】
  fafnir_env.py の get_state_vector() が返す 47次元ベクトル
  （基本23次元 + 入札履歴〔勝敗×色ごとの累積入札枚数〕24次元）。
  生の値は枚数・スコアなど単位がバラバラなので、
  まず BatchNorm で正規化してからエンコーダに渡す。

【共有エンコーダ (SharedEncoder)】
  全結合層 × 3 + ReLU + Dropout の積み重ね。
  Policy / Value の両ヘッドがこのエンコーダを共有する。
  共有することで「状態の表現」を2つのヘッドが協調して学習できる。

【Policy ヘッド (PolicyHead)】
  各色（GOLD + 5色 = 6色）ごとに「何枚入札するか」を独立に選ぶ。
  色ごとに 0〜MAX_BID_PER_COLOR 枚のカテゴリカル分布を出力する
  マルチヘッド構造になっている。

  例: 赤を2枚、青を0枚、金を1枚 → action = [2, 0, 0, 0, 0, 1] のようなベクトル

【Value ヘッド (ValueHead)】
  現在の状態価値 V(s) をスカラーで出力する。
  PPO の advantage 計算に使用する。

【FafnirNet (メインクラス)】
  SharedEncoder + PolicyHead + ValueHead をまとめたクラス。
  forward() で policy_logits と value の両方を返す。
  act() で実際の行動サンプリングと log_prob の計算も行う。

=============================================================================
■ 行動空間の設計
=============================================================================

  色ごとに独立した Categorical 分布を使う「マルチヘッド」方式を採用。

  理由:
    入札可能な組み合わせ（例: 手元10枚から何色を何枚選ぶか）は
    組み合わせ爆発が起きるため、全パターンを1つの分類器で扱えない。
    色ごとに独立して枚数を選ぶことで行動空間を O(color × max_bid) に収める。

  1色あたりの選択肢: 0枚 〜 MAX_BID_PER_COLOR 枚 = (MAX_BID_PER_COLOR+1) クラス
  色数: 6 (GOLD + 5色)
  Policy ヘッドの出力総次元: 6 × (MAX_BID_PER_COLOR+1)

=============================================================================
■ 正規化の設計
=============================================================================

  入力を BatchNorm1d で正規化する理由:
    - 手元枚数(0〜12)・スコア(0〜1000+)・ラウンド数 などのスケールが大きく異なる
    - 正規化しないと大きい値の特徴量が勾配を支配して学習が不安定になる
    - BatchNorm は学習時は mini-batch 統計、推論時は running statistics を使う

=============================================================================
■ Dropout の設計
=============================================================================

  Dropout(p=0.1) をエンコーダの各層後に付ける。
  過学習を防ぐ効果があるが、推論時(eval モード)は自動的に無効になる。

=============================================================================
■ 依存ライブラリ
=============================================================================
  pip install torch
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

# =============================================================================
# Constants
# =============================================================================
COLORS = ["red", "orange", "yellow", "green", "blue"]
GOLD = "gold"
ALL_COLORS = [GOLD] + COLORS          # インデックス順: 0=gold,1=red,...,5=blue

STATE_DIM = 47                        # fafnir_env.get_state_vector() の出力次元
MAX_BID_PER_COLOR = 5                 # 1色あたり最大何枚まで入札を考慮するか
NUM_COLORS = len(ALL_COLORS)          # 6

# 各色の選択肢数: 0枚〜MAX_BID_PER_COLOR 枚 = MAX_BID_PER_COLOR+1 クラス
NUM_BID_CLASSES = MAX_BID_PER_COLOR + 1  # 6 クラス


# =============================================================================
# SharedEncoder
# =============================================================================
class SharedEncoder(nn.Module):
    """
    状態ベクトルを Policy/Value 共通の潜在表現に変換する。

    構成:
      BatchNorm1d → [Linear → ReLU → Dropout] × num_layers
    """

    def __init__(
        self,
        input_dim: int = STATE_DIM,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_norm = nn.BatchNorm1d(input_dim)

        layers: List[nn.Module] = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            in_dim = hidden_dim

        self.net = nn.Sequential(*layers)
        self.output_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, STATE_DIM)  または  (STATE_DIM,) の1サンプル
        戻り値: (batch, hidden_dim)
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)   # (1, STATE_DIM) に変換
        x = self.input_norm(x)
        return self.net(x)       # (batch, hidden_dim)


# =============================================================================
# PolicyHead
# =============================================================================
class PolicyHead(nn.Module):
    """
    潜在表現 → 各色の入札枚数の logits。

    各色に対して独立した Linear 層を持つ（マルチヘッド構造）。
    出力: (batch, NUM_COLORS, NUM_BID_CLASSES)
      - 軸0: バッチ
      - 軸1: 色インデックス (0=GOLD, 1=red, ..., 5=blue)
      - 軸2: 入札枚数クラス (0枚〜MAX_BID_PER_COLOR枚)
    """

    def __init__(self, input_dim: int = 128):
        super().__init__()

        # 各色ごとに独立した線形層
        self.heads = nn.ModuleList([
            nn.Linear(input_dim, NUM_BID_CLASSES)
            for _ in range(NUM_COLORS)
        ])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: (batch, input_dim)
        戻り値: (batch, NUM_COLORS, NUM_BID_CLASSES)
        """
        logits_list = [head(h) for head in self.heads]  # 各 (batch, NUM_BID_CLASSES)
        return torch.stack(logits_list, dim=1)           # (batch, NUM_COLORS, NUM_BID_CLASSES)


# =============================================================================
# ValueHead
# =============================================================================
class ValueHead(nn.Module):
    """
    潜在表現 → 状態価値 V(s) のスカラー。

    2層の MLP で非線形性を確保する。
    """

    def __init__(self, input_dim: int = 128, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: (batch, input_dim)
        戻り値: (batch, 1)
        """
        return self.net(h)


# =============================================================================
# FafnirNet  (メインクラス)
# =============================================================================
class FafnirNet(nn.Module):
    """
    ファフニル用 Actor-Critic ネットワーク。

    SharedEncoder → PolicyHead (Actor)
                 └→ ValueHead  (Critic)

    使い方:
        net = FafnirNet()
        state_vec = env.get_state_vector(player_index)
        action, log_prob, value = net.act(state_vec)

        # 学習時
        logits, value = net(state_tensor)
    """

    def __init__(
        self,
        input_dim: int = STATE_DIM,
        hidden_dim: int = 128,
        num_encoder_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.encoder = SharedEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_encoder_layers,
            dropout=dropout,
        )
        self.policy_head = PolicyHead(input_dim=hidden_dim)
        self.value_head  = ValueHead(input_dim=hidden_dim, hidden_dim=hidden_dim // 2)

        # 重みの初期化
        self._init_weights()

    def _init_weights(self):
        """
        Linear 層を Xavier 初期化する。
        ReLU 後の分散を安定させるための一般的な手法。
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, STATE_DIM)
        戻り値:
          logits : (batch, NUM_COLORS, NUM_BID_CLASSES)
          value  : (batch, 1)
        """
        h = self.encoder(x)
        logits = self.policy_head(h)
        value  = self.value_head(h)
        return logits, value

    # ------------------------------------------------------------------
    # act()  推論用: 行動をサンプリングして log_prob も返す
    # ------------------------------------------------------------------
    @torch.no_grad()
    def act(
        self,
        state_vec: List[float],
        hand: List[str],
        offer: List[str],
        deterministic: bool = False,
    ) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
        """
        状態ベクトルから実際の入札リストをサンプリングする。

        Parameters
        ----------
        state_vec    : get_state_vector() の出力 (長さ23のリスト)
        hand         : 自分の手元の宝石リスト (実際に持っているもの)
        offer        : 場のオファーリスト (入札禁止色の除外に使用)
        deterministic: True なら argmax (テスト時に使用), False ならサンプリング

        Returns
        -------
        bid       : 入札する宝石リスト  例: ["red", "red", "gold"]
        log_prob  : 行動の log 確率 (スカラー tensor)  学習時に使用
        value     : V(s) のスカラー tensor
        """
        self.eval()
        x = torch.tensor(state_vec, dtype=torch.float32).unsqueeze(0)  # (1, STATE_DIM)
        logits, value = self(x)   # (1, NUM_COLORS, NUM_BID_CLASSES), (1, 1)

        # 各色の手持ち枚数を調べてマスクを作る
        forbidden = set(offer)
        hand_count = {c: hand.count(c) for c in ALL_COLORS}

        log_prob_sum = torch.tensor(0.0)
        bid: List[str] = []

        for ci, color in enumerate(ALL_COLORS):
            color_logits = logits[0, ci, :]          # (NUM_BID_CLASSES,)

            # 禁止色・手持ちを超える枚数をマスク (-inf にして確率を0に)
            max_possible = 0 if color in forbidden else hand_count.get(color, 0)
            max_possible = min(max_possible, MAX_BID_PER_COLOR)

            mask = torch.full((NUM_BID_CLASSES,), float("-inf"))
            mask[:max_possible + 1] = 0.0          # 0〜max_possible は選択可能
            masked_logits = color_logits + mask

            dist = Categorical(logits=masked_logits)

            if deterministic:
                n_bid = int(masked_logits.argmax().item())
            else:
                n_bid = int(dist.sample().item())

            log_prob_sum = log_prob_sum + dist.log_prob(torch.tensor(n_bid))
            bid.extend([color] * n_bid)

        return bid, log_prob_sum, value.squeeze()

    # ------------------------------------------------------------------
    # evaluate()  学習時: 与えられた action の log_prob と entropy を計算
    # ------------------------------------------------------------------
    def evaluate(
        self,
        state_tensor: torch.Tensor,
        action_tensor: torch.Tensor,
        hand_counts_tensor: torch.Tensor,
        offer_mask_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        PPO の update() から呼ばれる学習時の評価関数。

        Parameters
        ----------
        state_tensor      : (batch, STATE_DIM)
        action_tensor     : (batch, NUM_COLORS)  各色の入札枚数
        hand_counts_tensor: (batch, NUM_COLORS)  各色の手持ち枚数（マスク用）
        offer_mask_tensor : (batch, NUM_COLORS)  禁止色なら1

        Returns
        -------
        log_probs : (batch,)  各サンプルの log π(a|s)
        values    : (batch,)  V(s)
        entropy   : (batch,)  方策エントロピー（探索促進に使用）
        """
        logits, values = self(state_tensor)  # (batch, NUM_COLORS, NUM_BID_CLASSES), (batch,1)

        batch_size = state_tensor.shape[0]
        log_probs = torch.zeros(batch_size)
        entropy   = torch.zeros(batch_size)

        for ci in range(NUM_COLORS):
            color_logits = logits[:, ci, :]              # (batch, NUM_BID_CLASSES)

            # マスク: 禁止色は0枚のみ選択可能にする
            # hand_counts で手持ちを超える枚数もマスク
            max_counts = hand_counts_tensor[:, ci].long()           # (batch,)
            is_forbidden = offer_mask_tensor[:, ci].unsqueeze(1)    # (batch, 1)

            # (batch, NUM_BID_CLASSES) のマスクを作成
            bid_range = torch.arange(NUM_BID_CLASSES).unsqueeze(0)  # (1, NUM_BID_CLASSES)
            count_mask = bid_range <= max_counts.unsqueeze(1)        # (batch, NUM_BID_CLASSES)
            forbid_mask = (bid_range == 0) | (~is_forbidden.bool())  # 禁止色は0枚のみOK

            combined_mask = count_mask & forbid_mask
            neg_inf = torch.full_like(color_logits, float("-inf"))
            masked_logits = torch.where(combined_mask, color_logits, neg_inf)

            dist = Categorical(logits=masked_logits)
            actions_ci = action_tensor[:, ci]

            log_probs = log_probs + dist.log_prob(actions_ci)
            entropy   = entropy   + dist.entropy()

        return log_probs, values.squeeze(-1), entropy

    # ------------------------------------------------------------------
    # save / load
    # ------------------------------------------------------------------
    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(self.state_dict(), path)
        print(f"[FafnirNet] saved → {path}")

    def load(self, path: str, map_location: str = "cpu"):
        self.load_state_dict(torch.load(path, map_location=map_location))
        print(f"[FafnirNet] loaded ← {path}")


# =============================================================================
# 動作確認
# =============================================================================
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from fafnir_env import FafnirEnv

    net = FafnirNet()
    print(net)
    total_params = sum(p.numel() for p in net.parameters())
    print(f"\n総パラメータ数: {total_params:,}")

    # ── ダミー入力で forward テスト ──
    dummy = torch.randn(4, STATE_DIM)   # batch=4
    logits, value = net(dummy)
    print(f"\nlogits.shape = {logits.shape}")   # (4, 6, 6)
    print(f"value.shape  = {value.shape}")    # (4, 1)

    # ── 実環境での act テスト ──
    env = FafnirEnv()
    env.reset()
    obs = env.get_obs(0)
    sv  = env.get_state_vector(0)

    bid, log_prob, val = net.act(
        state_vec=sv,
        hand=obs["my_hand"],
        offer=obs["offer"],
    )
    print(f"\nact() テスト:")
    print(f"  bid      = {bid}")
    print(f"  log_prob = {log_prob:.4f}")
    print(f"  value    = {val:.4f}")