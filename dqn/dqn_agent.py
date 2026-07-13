"""
dqn_agent.py
ファフニルDQNのエージェント（経験再生バッファ + 学習ステップ）。

=============================================================================
■ DQN の最小構成要素
=============================================================================

【経験再生 (Experience Replay)】
  遷移 (s, a, r, s', done) をリングバッファに貯め、
  学習時にランダムサンプリングする。
  時系列相関を壊してミニバッチ学習を安定させる。

【ターゲットネットワーク (Target Network)】
  TDターゲット計算専用のネットワークを別に持ち、
  一定ステップごとにオンラインネットワークの重みをコピー（ハード更新）する。
  ターゲットが学習中のネットワークに引きずられて発散するのを防ぐ。

【TDターゲット（分岐型Q-Networkの場合）】
  Q(s, a) = Σ_c Q_c(s, a_c) と定義しているので、

      y = r + γ * (1 - done) * Σ_c max_{a'_c ∈ 合法} Q^target_c(s', a'_c)

  次状態の max は合法行動（禁止色・手持ち枚数）でマスクした上で
  各色ヘッド独立に取る。

【損失】
  L = SmoothL1( Q(s, a), y )
  Huber損失を使うことで、報酬スケールが大きいステップ
  （ラウンド終了時の相対報酬 + 勝利ボーナス）でも勾配が暴れにくい。

=============================================================================
■ 依存ライブラリ
=============================================================================
  pip install torch
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dqn_network import (
    ALL_COLORS,
    NUM_COLORS,
    QNet,
    batch_legal_mask,
)


# =============================================================================
# Transition / ReplayBuffer
# =============================================================================
@dataclass
class Transition:
    """1ステップ分の遷移。"""
    state:                List[float]   # s   (STATE_DIM,)
    action:               List[int]     # a   各色の入札枚数 (NUM_COLORS,)
    reward:               float         # r
    next_state:           List[float]   # s'  (STATE_DIM,)
    done:                 float         # エピソード境界なら1.0（ブートストラップ打ち切り）
    next_hand_counts:     List[int]     # s' での各色の手持ち枚数（マスク用）
    next_offer_forbidden: List[int]     # s' での禁止色フラグ（マスク用）


class ReplayBuffer:
    """固定長リングバッファ。"""

    def __init__(self, capacity: int = 50_000):
        self.buf: deque = deque(maxlen=capacity)

    def push(self, t: Transition):
        self.buf.append(t)

    def __len__(self) -> int:
        return len(self.buf)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        batch = random.sample(self.buf, batch_size)
        return {
            "states":      torch.tensor([t.state for t in batch], dtype=torch.float32),
            "actions":     torch.tensor([t.action for t in batch], dtype=torch.long),
            "rewards":     torch.tensor([t.reward for t in batch], dtype=torch.float32),
            "next_states": torch.tensor([t.next_state for t in batch], dtype=torch.float32),
            "dones":       torch.tensor([t.done for t in batch], dtype=torch.float32),
            "next_hand_counts":
                torch.tensor([t.next_hand_counts for t in batch], dtype=torch.long),
            "next_offer_forbidden":
                torch.tensor([t.next_offer_forbidden for t in batch], dtype=torch.long),
        }


# =============================================================================
# DQNAgent
# =============================================================================
class DQNAgent:
    """
    最小構成のDQNエージェント。

    使い方:
        agent = DQNAgent()
        bid, action = agent.select_action(obs, state_vec, epsilon)
        agent.buffer.push(Transition(...))
        loss = agent.train_step()        # バッファが足りなければ None
        agent.sync_target()              # 一定ステップごとに呼ぶ
    """

    def __init__(
        self,
        gamma:       float = 0.99,
        lr:          float = 1e-4,
        batch_size:  int   = 64,
        buffer_size: int   = 50_000,
        grad_clip:   float = 10.0,
    ):
        self.gamma      = gamma
        self.batch_size = batch_size
        self.grad_clip  = grad_clip

        self.q        = QNet()
        self.target_q = QNet()
        self.sync_target()
        self.target_q.eval()

        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer    = ReplayBuffer(capacity=buffer_size)

    # ------------------------------------------------------------------
    # 行動選択
    # ------------------------------------------------------------------
    def select_action(
        self,
        obs:       Dict[str, Any],
        state_vec: List[float],
        epsilon:   float,
    ) -> Tuple[List[str], List[int]]:
        """
        観測から ε-greedy で入札を選ぶ。

        Returns
        -------
        bid    : 入札する宝石リスト（env.step() に渡す形式）
        action : 各色の入札枚数（Transition に記録する形式）
        """
        return self.q.act(
            state_vec = state_vec,
            hand      = obs["my_hand"],
            offer     = obs["offer"],
            epsilon   = epsilon,
        )

    # ------------------------------------------------------------------
    # 学習ステップ
    # ------------------------------------------------------------------
    def train_step(self) -> Optional[float]:
        """
        バッファからミニバッチを1回サンプリングして勾配更新する。
        バッファが batch_size 未満なら何もしない（None を返す）。
        """
        if len(self.buffer) < self.batch_size:
            return None

        batch = self.buffer.sample(self.batch_size)

        # ── Q(s, a) = Σ_c Q_c(s, a_c) ──
        self.q.train()
        q_all = self.q(batch["states"])                                  # (B, 6, C)
        q_sa = q_all.gather(2, batch["actions"].unsqueeze(2)).squeeze(2)  # (B, 6)
        q_sa = q_sa.sum(dim=1)                                           # (B,)

        # ── TDターゲット: y = r + γ(1-done) Σ_c max_legal Q^target_c(s',·) ──
        with torch.no_grad():
            tq = self.target_q(batch["next_states"])                     # (B, 6, C)
            legal = batch_legal_mask(
                batch["next_hand_counts"], batch["next_offer_forbidden"]
            )
            neg_inf = torch.full_like(tq, float("-inf"))
            tq_masked = torch.where(legal, tq, neg_inf)
            next_v = tq_masked.max(dim=2).values.sum(dim=1)              # (B,)
            y = batch["rewards"] + self.gamma * (1.0 - batch["dones"]) * next_v

        loss = F.smooth_l1_loss(q_sa, y)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.grad_clip)
        self.optimizer.step()

        return float(loss.item())

    # ------------------------------------------------------------------
    # ターゲットネットワーク同期（ハード更新）
    # ------------------------------------------------------------------
    def sync_target(self):
        self.target_q.load_state_dict(self.q.state_dict())

    # ------------------------------------------------------------------
    # save / load
    # ------------------------------------------------------------------
    def save(self, path: str):
        self.q.save(path)

    def load(self, path: str):
        self.q.load(path)
        self.sync_target()


# =============================================================================
# 動作確認: 1エピソード分の遷移収集 + 数回の学習ステップ
# =============================================================================
if __name__ == "__main__":
    import os
    import sys
    ML_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "machine_learning"))
    sys.path.insert(0, ML_DIR)
    from fafnir_env import FafnirEnv

    env = FafnirEnv(score_to_win=40)
    env.reset()
    agent = DQNAgent(batch_size=32)

    # 遷移を収集
    for _ in range(200):
        obs0 = env.get_obs(0)
        obs1 = env.get_obs(1)
        sv0  = env.get_state_vector(0)
        sv1  = env.get_state_vector(1)

        bid0, act0 = agent.select_action(obs0, sv0, epsilon=1.0)
        bid1, _    = agent.select_action(obs1, sv1, epsilon=1.0)

        _, rewards, done, info = env.step([bid0, bid1])
        reward = float(rewards[0]) - float(rewards[1])

        next_obs0 = env.get_obs(0)
        next_sv0  = env.get_state_vector(0)
        offer_set = set(next_obs0["offer"])
        agent.buffer.push(Transition(
            state                = sv0,
            action               = act0,
            reward               = reward,
            next_state           = next_sv0,
            done                 = 1.0 if info["round_end"] else 0.0,
            next_hand_counts     = [next_obs0["my_hand"].count(c) for c in ALL_COLORS],
            next_offer_forbidden = [1 if c in offer_set else 0 for c in ALL_COLORS],
        ))
        if done:
            env.reset()

    print(f"buffer size = {len(agent.buffer)}")

    for i in range(5):
        loss = agent.train_step()
        print(f"train_step {i+1}: loss = {loss:.4f}")

    agent.sync_target()
    print("OK")
