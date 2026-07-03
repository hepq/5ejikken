"""
agent.py
ファフニル強化学習用 PPO エージェント。

=============================================================================
■ 設計の概要
=============================================================================

【PPO (Proximal Policy Optimization) とは】
  強化学習の方策勾配法の一種。
  「新しい方策が古い方策から大きく離れすぎないよう」クリップして
  安定した学習を実現するのが特徴。

  通常の方策勾配法の問題点:
    学習率が大きいと方策が急激に変わり、学習が崩壊しやすい。
  PPO の解決策:
    新旧方策の比率 r = π_new(a|s) / π_old(a|s) を [1-ε, 1+ε] にクリップし、
    大きな更新を抑制する。

【全体の流れ】
  1. rollout()  : 環境と対話してデータを収集し ReplayBuffer に蓄積
  2. update()   : Buffer からサンプルして PPO の loss を計算・逆伝播
  3. これを train.py から繰り返す

=============================================================================
■ ReplayBuffer の設計
=============================================================================

  1エピソード（またはN ステップ）分の遷移データを保持する。
  各遷移には以下が含まれる:

    state       : 状態ベクトル (23次元)
    action      : 各色の入札枚数 (6次元の整数ベクトル)
    log_prob    : その行動の log π_old(a|s)  ← PPO の重要度比計算に必要
    reward      : そのステップの報酬
    value       : V(s) の推定値  ← Advantage 計算に必要
    done        : エピソード終了フラグ
    hand_counts : 各色の手持ち枚数 (マスク再計算用)
    offer_mask  : 禁止色フラグ    (マスク再計算用)

=============================================================================
■ Advantage の計算 (GAE: Generalized Advantage Estimation)
=============================================================================

  Advantage A(s,a) = Q(s,a) - V(s)
    = 「この行動は平均より良かったか」を表す指標

  GAE はこれを多ステップで推定する手法:
    δ_t = r_t + γ·V(s_{t+1}) - V(s_t)   (TD誤差)
    A_t = δ_t + γλ·δ_{t+1} + (γλ)²·δ_{t+2} + ...

  パラメータ:
    γ (gamma)  : 割引率。将来の報酬をどれだけ重視するか。
    λ (lam)    : GAE のバイアス・分散トレードオフ。
                 λ=1 → 分散大・バイアス小 (MC に近い)
                 λ=0 → 分散小・バイアス大 (TD に近い)
                 通常 0.95 前後が安定。

=============================================================================
■ PPO Loss の構成
=============================================================================

  total_loss = policy_loss + c1 * value_loss - c2 * entropy_bonus

  policy_loss (Actor の損失):
    r_t = exp(log_π_new - log_π_old)   (新旧方策の比率)
    L_clip = -mean( min(r_t * A_t,  clip(r_t, 1-ε, 1+ε) * A_t) )
    クリップで大きな更新を防ぐ。

  value_loss (Critic の損失):
    L_value = MSE(V(s), returns)
    returns = A_t + V_old(s)  (Advantage + 元の価値推定)

  entropy_bonus (探索促進):
    H = -Σ π(a|s) log π(a|s)
    エントロピーが高いほど方策が多様 → 探索を促進する。
    係数 c2 が大きすぎると方策がランダムになるので注意。

=============================================================================
■ ハイパーパラメータの目安
=============================================================================

  gamma       = 0.99    将来報酬の割引率
  lam         = 0.95    GAE のλ
  clip_eps    = 0.2     PPO クリップの幅
  lr          = 3e-4    Adam の学習率
  epochs      = 4       1バッファあたりの更新回数
  batch_size  = 64      ミニバッチサイズ
  c1          = 0.5     value_loss の係数
  c2          = 0.01    entropy_bonus の係数

=============================================================================
■ 依存ライブラリ
=============================================================================
  pip install torch
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from network import (
    ALL_COLORS,
    NUM_COLORS,
    NUM_BID_CLASSES,
    STATE_DIM,
    FafnirNet,
)

# =============================================================================
# Transition  (1ステップ分のデータ)
# =============================================================================
@dataclass #デコレーターを使うことで、クラスの定義を簡略化し、イミュータブルなデータ構造を作成することができます。
class Transition:
    state:       List[float]   # 状態ベクトル (23次元)
    action:      List[int]     # 各色の入札枚数 (6次元)
    log_prob:    float         # log π_old(a|s)
    reward:      float         # そのステップの報酬
    value:       float         # V(s) の推定値
    done:        bool          # エピソード終了フラグ
    hand_counts: List[int]     # 各色の手持ち枚数 (マスク再計算用)
    offer_mask:  List[int]     # 禁止色なら1 (マスク再計算用)


# =============================================================================
# ReplayBuffer
# =============================================================================
class ReplayBuffer:
    """
    1回の rollout 分の遷移データを蓄積するバッファ。

    PPO はオンポリシー（自分が集めたデータだけで学習）なので、
    update() 後は clear() でデータを破棄する。
    """

    def __init__(self):
        self.transitions: List[Transition] = []

    def push(self, t: Transition):
        self.transitions.append(t)

    def clear(self):
        self.transitions = []

    def __len__(self) -> int:
        return len(self.transitions)

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = 0.99,
        lam: float = 0.95,
    ) -> Tuple[List[float], List[float]]:
        """
        GAE (Generalized Advantage Estimation) で Advantage と Return を計算する。

        Parameters
        ----------
        last_value : バッファ最後の状態の V(s) 推定値
                     エピソード途中で切り捨てた場合にブートストラップに使う。
        gamma      : 割引率
        lam        : GAE の λ

        Returns
        -------
        returns    : R_t = A_t + V(s_t)  (Critic の学習目標)
        advantages : A_t                 (Actor の学習信号)
        """
        transitions = self.transitions
        n = len(transitions)
        advantages = [0.0] * n
        returns    = [0.0] * n

        gae = 0.0
        next_value = last_value

        # 逆順に計算（時刻 T → 0）
        for i in reversed(range(n)):
            t = transitions[i]
            mask = 0.0 if t.done else 1.0  # エピソード終端は次ステップの価値を無視

            # TD 誤差: δ_t = r_t + γ V(s_{t+1}) - V(s_t)
            delta = t.reward + gamma * next_value * mask - t.value

            # GAE: A_t = δ_t + γλ A_{t+1}
            gae = delta + gamma * lam * mask * gae

            advantages[i] = gae
            returns[i]    = gae + t.value
            next_value    = t.value

        return returns, advantages

    def make_tensors(
        self,
        returns: List[float],
        advantages: List[float],
    ) -> Dict[str, torch.Tensor]:
        """
        学習用のテンソル辞書を作る。
        """
        n = len(self.transitions)

        states       = torch.zeros(n, STATE_DIM)
        actions      = torch.zeros(n, NUM_COLORS, dtype=torch.long)
        old_log_prob = torch.zeros(n)
        ret_t        = torch.zeros(n)
        adv_t        = torch.zeros(n)
        hand_counts  = torch.zeros(n, NUM_COLORS)
        offer_masks  = torch.zeros(n, NUM_COLORS)

        for i, t in enumerate(self.transitions):
            states[i]       = torch.tensor(t.state,       dtype=torch.float32)
            actions[i]      = torch.tensor(t.action,      dtype=torch.long)
            old_log_prob[i] = t.log_prob
            ret_t[i]        = returns[i]
            adv_t[i]        = advantages[i]
            hand_counts[i]  = torch.tensor(t.hand_counts, dtype=torch.float32)
            offer_masks[i]  = torch.tensor(t.offer_mask,  dtype=torch.float32)

        # Advantage の正規化（学習安定化）
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        return {
            "states":       states,
            "actions":      actions,
            "old_log_prob": old_log_prob,
            "returns":      ret_t,
            "advantages":   adv_t,
            "hand_counts":  hand_counts,
            "offer_masks":  offer_masks,
        }


# =============================================================================
# PPOAgent
# =============================================================================
class PPOAgent:
    """
    ファフニル用 PPO エージェント。

    使い方:
        agent = PPOAgent()
        # 行動選択
        bid, transition = agent.select_action(obs, state_vec)
        # 報酬を記録して Buffer に追加
        transition.reward = reward
        transition.done   = done
        agent.buffer.push(transition)
        # 一定ステップ溜まったら更新
        stats = agent.update()
    """

    def __init__(
        self,
        gamma:      float = 0.99,
        lam:        float = 0.95,
        clip_eps:   float = 0.2,
        lr:         float = 3e-4,
        epochs:     int   = 4,
        batch_size: int   = 64,
        c1:         float = 0.5,   # value_loss の係数
        c2:         float = 0.01,  # entropy_bonus の係数
        device:     str   = "cpu",
    ):
        self.gamma      = gamma
        self.lam        = lam
        self.clip_eps   = clip_eps
        self.epochs     = epochs
        self.batch_size = batch_size
        self.c1         = c1
        self.c2         = c2
        self.device     = torch.device(device)

        self.net    = FafnirNet().to(self.device)
        self.optim  = optim.Adam(self.net.parameters(), lr=lr)
        self.buffer = ReplayBuffer()

    # ------------------------------------------------------------------
    # 行動選択
    # ------------------------------------------------------------------
    def select_action(
        self,
        obs: Dict[str, Any],
        state_vec: List[float],
    ) -> Tuple[List[str], Transition]:
        """
        観測から入札リストをサンプリングし、
        後で Buffer に push するための Transition を作って返す。

        reward と done は呼び出し元で埋めること。

        Returns
        -------
        bid        : 入札する宝石のリスト  例: ["red", "blue"]
        transition : reward / done 未設定の Transition オブジェクト
        """
        hand  = obs["my_hand"]
        offer = obs["offer"]

        bid, log_prob, value = self.net.act(
            state_vec=state_vec,
            hand=hand,
            offer=offer,
            deterministic=False,
        )

        # action を色ごとの枚数ベクトルに変換
        action_vec = [bid.count(c) for c in ALL_COLORS]

        # マスク情報を保存（update 時に再計算するため）
        forbidden = set(offer)
        hand_counts = [hand.count(c) for c in ALL_COLORS]
        offer_mask  = [1 if c in forbidden else 0 for c in ALL_COLORS]

        t = Transition(
            state       = state_vec,
            action      = action_vec,
            log_prob    = log_prob.item(),
            reward      = 0.0,   # 後で設定
            value       = value.item(),
            done        = False,  # 後で設定
            hand_counts = hand_counts,
            offer_mask  = offer_mask,
        )

        return bid, t

    # ------------------------------------------------------------------
    # PPO 更新
    # ------------------------------------------------------------------
    def update(self, last_value: float = 0.0) -> Dict[str, float]:
        """
        ReplayBuffer のデータを使って PPO の更新を行う。
        更新後はバッファをクリアする。

        Parameters
        ----------
        last_value : バッファ末尾の状態の V(s)。
                     エピソード途中で切り捨てた場合にブートストラップ用。
                     エピソード終端なら 0.0 でよい。

        Returns
        -------
        stats : 各 loss の平均値を含む辞書（ログ用）
        """
        if len(self.buffer) == 0:
            return {}

        # GAE で Advantage と Return を計算
        returns, advantages = self.buffer.compute_returns_and_advantages(
            last_value=last_value,
            gamma=self.gamma,
            lam=self.lam,
        )

        # テンソル化
        batch = self.buffer.make_tensors(returns, advantages)
        n = len(self.buffer)

        self.net.train()

        total_policy_loss = 0.0
        total_value_loss  = 0.0
        total_entropy     = 0.0
        update_count      = 0

        # epochs 回ミニバッチ更新
        for _ in range(self.epochs):
            # ミニバッチのインデックスをシャッフル
            indices = list(range(n))
            random.shuffle(indices)

            for start in range(0, n, self.batch_size):
                idx = indices[start : start + self.batch_size]
                if len(idx) < 2:
                    # BatchNorm は 2 サンプル以上必要
                    continue

                mb = {k: v[idx].to(self.device) for k, v in batch.items()}

                # ── 新方策で log_prob / value / entropy を計算 ──
                new_log_probs, new_values, entropy = self.net.evaluate(
                    state_tensor       = mb["states"],
                    action_tensor      = mb["actions"],
                    hand_counts_tensor = mb["hand_counts"],
                    offer_mask_tensor  = mb["offer_masks"],
                )

                # ── Policy Loss (PPO-Clip) ──
                # 新旧方策の比率
                ratio = torch.exp(new_log_probs - mb["old_log_prob"])

                adv = mb["advantages"]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # ── Value Loss (MSE) ──
                value_loss = nn.functional.mse_loss(new_values, mb["returns"])

                # ── Entropy Bonus ──
                entropy_mean = entropy.mean()

                # ── 合計 Loss ──
                loss = policy_loss + self.c1 * value_loss - self.c2 * entropy_mean

                self.optim.zero_grad()
                loss.backward()
                # 勾配クリッピング（勾配爆発の防止）
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=0.5)
                self.optim.step()

                total_policy_loss += policy_loss.item()
                total_value_loss  += value_loss.item()
                total_entropy     += entropy_mean.item()
                update_count      += 1

        self.buffer.clear()
        self.net.eval()

        if update_count == 0:
            return {}

        return {
            "policy_loss": total_policy_loss / update_count,
            "value_loss":  total_value_loss  / update_count,
            "entropy":     total_entropy     / update_count,
        }

    # ------------------------------------------------------------------
    # save / load
    # ------------------------------------------------------------------
    def save(self, path: str):
        self.net.save(path)

    def load(self, path: str):
        self.net.load(path)


# =============================================================================
# 動作確認
# =============================================================================
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from fafnir_env import FafnirEnv

    env   = FafnirEnv()
    agent = PPOAgent()

    print("=== PPOAgent 動作確認 ===")
    print(f"デバイス: {agent.device}")
    print(f"ネットワーク総パラメータ数: {sum(p.numel() for p in agent.net.parameters()):,}")

    # ── 1エピソード分の rollout テスト ──
    env.reset()
    done = False
    step = 0

    while not done:
        obs0 = env.get_obs(0)
        obs1 = env.get_obs(1)
        sv0  = env.get_state_vector(0)
        sv1  = env.get_state_vector(1)

        bid0, t0 = agent.select_action(obs0, sv0)
        bid1, t1 = agent.select_action(obs1, sv1)

        obs_list, rewards, done, info = env.step([bid0, bid1])

        # P0 分だけ Buffer に記録
        t0.reward = float(rewards[0])
        t0.done   = done
        agent.buffer.push(t0)

        step += 1
        if step % 10 == 0:
            print(f"  step={step:3d}  reward=({rewards[0]:+.1f}, {rewards[1]:+.1f})"
                  f"  done={done}  buffer={len(agent.buffer)}")

    print(f"\n総ステップ数: {step}")
    print(f"Buffer サイズ: {len(agent.buffer)}")

    # ── update テスト ──
    stats = agent.update(last_value=0.0)
    print(f"\nupdate() 後の stats:")
    for k, v in stats.items():
        print(f"  {k}: {v:.4f}")

    print(f"Buffer クリア後サイズ: {len(agent.buffer)}")
    print("\n✅ 動作確認完了")
