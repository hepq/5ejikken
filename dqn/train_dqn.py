"""
train_dqn.py
ファフニルDQN 自己対戦トレーニングループ。

=============================================================================
■ 設計の概要
=============================================================================

machine_learning/train.py（PPO版）の設計をDQNに置き換えたもの。
環境・状態ベクトル・報酬設計・評価用対戦相手（Apex EV Maximizer）は
PPO版のものをそのまま利用する。

【学習の流れ（1ステップ）】

  ┌─────────────────────────────────┐
  │ 1. 両プレイヤーが ε-greedy で行動 │
  │    （自己対戦: 同じQ-Networkを使用）│
  └────────────────┬────────────────┘
                   │
  ┌────────────────▼────────────────┐
  │ 2. P0 の遷移を ReplayBuffer に蓄積│
  └────────────────┬────────────────┘
                   │
  ┌────────────────▼────────────────┐
  │ 3. ミニバッチで1回勾配更新        │
  │    （LEARN_START ステップ以降）   │
  └────────────────┬────────────────┘
                   │
  ┌────────────────▼────────────────┐
  │ 4. TARGET_UPDATE ごとに           │
  │    ターゲットネットワークを同期    │
  └─────────────────────────────────┘

  + EVAL_INTERVAL ごとに Apex EV Maximizer と対戦して評価
  + SAVE_INTERVAL ごとにチェックポイント保存

【報酬設計（train.py と同じ）】
  ターン中間: 0（ラウンド終了時のみ報酬を与える）
  ラウンド終了: P0 の獲得点数 - P1 の獲得点数（相対報酬）
  ゲーム終了ボーナス: 勝利 +WIN_BONUS / 敗北 -WIN_BONUS

【エピソード境界（train.py と同じ考え方）】
  ラウンド終了時に手札・オファーがリセットされるため、
  ブートストラップ（次状態価値の伝播）はラウンド単位で打ち切る。
  ゲーム終了は必ずラウンド終了と同時に起こるので round_end だけ見ればよい。

【ε スケジュール】
  ε を EPS_START から EPS_END まで EPS_DECAY_STEPS かけて線形減衰。
  序盤はランダム行動で経験を広く集め、徐々にQ値に従った行動へ移行する。

=============================================================================
■ 実行方法
=============================================================================
  cd project/dqn
  python train_dqn.py --total-steps 200000

  引数一覧は python train_dqn.py --help を参照。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional

# ── machine_learning/ のモジュール（fafnir_env, train）を利用する ──
ML_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "machine_learning")
)
sys.path.insert(0, ML_DIR)

from fafnir_env import FafnirEnv                       # noqa: E402
from train import apex_bid, TRAIN_SCORE_TO_WIN, EVAL_SCORE_TO_WIN  # noqa: E402

from dqn_network import ALL_COLORS                     # noqa: E402
from dqn_agent import DQNAgent, Transition             # noqa: E402

# =============================================================================
# ハイパーパラメータ（デフォルト値）
# =============================================================================
TOTAL_STEPS     = 200_000  # 総環境ステップ数
LEARN_START     = 1_000    # 学習を開始するまでの蓄積ステップ数
TARGET_UPDATE   = 1_000    # ターゲットネットワーク同期間隔（ステップ）
EPS_START       = 1.0      # ε の初期値
EPS_END         = 0.05     # ε の最終値
EPS_DECAY_STEPS = 50_000   # ε を線形減衰させるステップ数
WIN_BONUS       = 10.0     # ゲーム勝利ボーナス報酬（train.py と同じ）
EVAL_INTERVAL   = 10_000   # 評価間隔（ステップ）
EVAL_GAMES      = 20       # 評価ゲーム数
SAVE_INTERVAL   = 20_000   # チェックポイント保存間隔（ステップ）
LOG_INTERVAL    = 500      # CSVログ書き出し間隔（ステップ）
CHECKPOINT_DIR  = "checkpoints"
LOG_PATH        = "dqn_train_log.csv"


# =============================================================================
# ε スケジュール
# =============================================================================
def epsilon_schedule(step: int, eps_start: float, eps_end: float, decay_steps: int) -> float:
    """step に応じた ε を線形補間で求める。decay_steps 以降は eps_end で固定。"""
    if decay_steps <= 0:
        return eps_end
    progress = min(step / decay_steps, 1.0)
    return eps_start + (eps_end - eps_start) * progress


# =============================================================================
# Logger
# =============================================================================
class Logger:
    """学習ログを CSV に書き出す（train.py の Logger と同じ形式）。"""

    def __init__(self, path: str):
        self.path = path
        with open(path, "w") as f:
            f.write("step,elapsed_sec,loss,epsilon,mean_reward,eval_margin_vs_apex\n")

    def write(
        self,
        step:        int,
        elapsed:     float,
        loss:        float,
        epsilon:     float,
        mean_reward: float,
        eval_margin: Optional[float],
    ):
        eval_str = f"{eval_margin:.2f}" if eval_margin is not None else ""
        with open(self.path, "a") as f:
            f.write(
                f"{step},{elapsed:.1f},{loss:.4f},{epsilon:.4f},"
                f"{mean_reward:.4f},{eval_str}\n"
            )


# =============================================================================
# 遷移の構築ヘルパー
# =============================================================================
def _mask_info(obs: Dict[str, Any]) -> tuple:
    """次状態の合法行動マスク用情報（手持ち枚数・禁止色フラグ）を作る。"""
    offer_set = set(obs["offer"])
    hand_counts = [obs["my_hand"].count(c) for c in ALL_COLORS]
    offer_forbidden = [1 if c in offer_set else 0 for c in ALL_COLORS]
    return hand_counts, offer_forbidden


# =============================================================================
# 評価（Apex EV Maximizer との対戦、train.py の evaluate_vs_apex に対応）
# =============================================================================
def evaluate_vs_apex(
    agent:        DQNAgent,
    n_games:      int = EVAL_GAMES,
    score_to_win: int = EVAL_SCORE_TO_WIN,
) -> float:
    """
    学習中のエージェントを P0（ε=0 の greedy）、Apex EV Maximizer を P1 として
    score_to_win 点先取のゲームを n_games 戦させ、
    ゲーム終了時点での (P0の得点 - P1の得点) の平均値を返す。
    """
    env = FafnirEnv(score_to_win=score_to_win)
    total_margin = 0.0

    for _ in range(n_games):
        env.reset()
        done = False
        info: Dict[str, Any] = {}

        while not done:
            obs0 = env.get_obs(0)
            obs1 = env.get_obs(1)
            sv0  = env.get_state_vector(0)

            bid0, _ = agent.select_action(obs0, sv0, epsilon=0.0)
            bid1 = apex_bid(obs1)

            _, _, done, info = env.step([bid0, bid1])

        scores = info["scores"]
        total_margin += scores[0] - scores[1]

    return total_margin / n_games


# =============================================================================
# メイン学習ループ
# =============================================================================
def train(args: argparse.Namespace):
    print("=" * 60)
    print("  ファフニル DQN 自己対戦トレーニング")
    print("=" * 60)
    print(f"  TOTAL_STEPS   : {args.total_steps}")
    print(f"  LEARN_START   : {args.learn_start}")
    print(f"  TARGET_UPDATE : {args.target_update}")
    print(f"  EPSILON       : {args.eps_start} → {args.eps_end}（{args.eps_decay_steps} step 線形減衰）")
    print(f"  WIN_BONUS     : {args.win_bonus}")
    print(f"  EVAL_INTERVAL : {args.eval_interval}（{args.eval_games} 戦）")
    print(f"  SAVE_INTERVAL : {args.save_interval}")
    print(f"  checkpoint    : {args.checkpoint_dir}")
    print(f"  log           : {args.log_path}")
    print("=" * 60)

    env = FafnirEnv(score_to_win=TRAIN_SCORE_TO_WIN)
    env.reset()

    agent = DQNAgent(
        gamma       = args.gamma,
        lr          = args.lr,
        batch_size  = args.batch_size,
        buffer_size = args.buffer_size,
    )
    logger = Logger(args.log_path)

    if args.resume:
        if os.path.exists(args.resume):
            agent.load(args.resume)
            print(f"[train_dqn] resumed from: {args.resume}")
        else:
            print(f"[train_dqn] WARNING: resume path not found: {args.resume}")

    start_time = time.time()
    window_reward = 0.0     # LOG_INTERVAL 内の累計報酬
    window_loss_sum = 0.0   # LOG_INTERVAL 内の loss 合計
    window_loss_n = 0

    for step in range(1, args.total_steps + 1):
        # ゲームが終わっていたらリセット（安全策）
        if env.game is None or env.game.phase == "GAME_END":
            env.reset()

        obs0 = env.get_obs(0)
        obs1 = env.get_obs(1)
        sv0  = env.get_state_vector(0)
        sv1  = env.get_state_vector(1)

        eps = epsilon_schedule(step, args.eps_start, args.eps_end, args.eps_decay_steps)

        # 自己対戦: P0・P1 ともに同じQ-Networkで行動（Bufferに積むのはP0のみ）
        bid0, act0 = agent.select_action(obs0, sv0, epsilon=eps)
        bid1, _    = agent.select_action(obs1, sv1, epsilon=eps)

        _, _, done, info = env.step([bid0, bid1])

        # ── 報酬（train.py と同じ設計）──
        if info["round_end"]:
            adds = info.get("score_adds", [0, 0])
            reward = float(adds[0]) - float(adds[1])
        else:
            reward = 0.0
        if done:
            if info.get("game_winner") == 0:
                reward += args.win_bonus
            else:
                reward -= args.win_bonus

        # ── 遷移を記録 ──
        next_obs0 = env.get_obs(0)
        next_sv0  = env.get_state_vector(0)
        next_hand_counts, next_offer_forbidden = _mask_info(next_obs0)

        agent.buffer.push(Transition(
            state                = sv0,
            action               = act0,
            reward               = reward,
            next_state           = next_sv0,
            done                 = 1.0 if info["round_end"] else 0.0,
            next_hand_counts     = next_hand_counts,
            next_offer_forbidden = next_offer_forbidden,
        ))
        window_reward += reward

        if done:
            env.reset()

        # ── 学習 ──
        if step >= args.learn_start:
            loss = agent.train_step()
            if loss is not None:
                window_loss_sum += loss
                window_loss_n += 1

        # ── ターゲットネットワーク同期 ──
        if step % args.target_update == 0:
            agent.sync_target()

        # ── 評価 ──
        eval_margin = None
        if step % args.eval_interval == 0:
            eval_margin = evaluate_vs_apex(
                agent, n_games=args.eval_games, score_to_win=EVAL_SCORE_TO_WIN
            )
            print(
                f"  ★ 評価 [step {step}]"
                f"  vs Apex EV Maximizer（{EVAL_SCORE_TO_WIN}点先取×{args.eval_games}戦）"
                f"  平均得点差(自分-相手): {eval_margin:+.1f}"
            )

        # ── ログ ──
        if step % args.log_interval == 0 or eval_margin is not None:
            elapsed = time.time() - start_time
            mean_loss = window_loss_sum / window_loss_n if window_loss_n > 0 else 0.0
            mean_reward = window_reward / args.log_interval
            print(
                f"[step {step:7d}/{args.total_steps}]"
                f"  {elapsed:7.1f}s"
                f"  eps={eps:.3f}"
                f"  reward={mean_reward:+.3f}"
                f"  loss={mean_loss:.4f}"
            )
            logger.write(step, elapsed, mean_loss, eps, mean_reward, eval_margin)
            window_reward = 0.0
            window_loss_sum = 0.0
            window_loss_n = 0

        # ── チェックポイント保存 ──
        if step % args.save_interval == 0:
            path = os.path.join(args.checkpoint_dir, f"dqn_step{step:07d}.pt")
            agent.save(path)

    # ── 最終保存 ──
    final_path = os.path.join(args.checkpoint_dir, f"dqn_step{args.total_steps:07d}.pt")
    agent.save(final_path)
    total_time = time.time() - start_time
    print(f"\n学習完了  総時間: {total_time:.1f}s")
    print(f"   最終チェックポイント: {final_path}")
    print(f"   ログ: {args.log_path}")


# =============================================================================
# エントリーポイント
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fafnir DQN 自己対戦トレーニング")

    # 学習スケジュール
    p.add_argument("--total-steps",     type=int,   default=TOTAL_STEPS,     help="総環境ステップ数")
    p.add_argument("--learn-start",     type=int,   default=LEARN_START,     help="学習開始までの蓄積ステップ数")
    p.add_argument("--eval-interval",   type=int,   default=EVAL_INTERVAL,   help="評価間隔（ステップ）")
    p.add_argument("--eval-games",      type=int,   default=EVAL_GAMES,      help="評価ゲーム数")
    p.add_argument("--save-interval",   type=int,   default=SAVE_INTERVAL,   help="保存間隔（ステップ）")
    p.add_argument("--log-interval",    type=int,   default=LOG_INTERVAL,    help="CSVログ間隔（ステップ）")
    p.add_argument("--win-bonus",       type=float, default=WIN_BONUS,       help="ゲーム勝利ボーナス報酬")

    # DQN ハイパーパラメータ
    p.add_argument("--gamma",           type=float, default=0.99,            help="割引率")
    p.add_argument("--lr",              type=float, default=1e-4,            help="Adam 学習率")
    p.add_argument("--batch-size",      type=int,   default=64,              help="ミニバッチサイズ")
    p.add_argument("--buffer-size",     type=int,   default=50_000,          help="経験再生バッファ容量")
    p.add_argument("--target-update",   type=int,   default=TARGET_UPDATE,   help="ターゲット同期間隔（ステップ）")
    p.add_argument("--eps-start",       type=float, default=EPS_START,       help="ε の初期値")
    p.add_argument("--eps-end",         type=float, default=EPS_END,         help="ε の最終値")
    p.add_argument("--eps-decay-steps", type=int,   default=EPS_DECAY_STEPS, help="ε の線形減衰ステップ数")

    # ファイルパス
    p.add_argument("--checkpoint-dir",  type=str,   default=CHECKPOINT_DIR,  help="チェックポイント保存先")
    p.add_argument("--log-path",        type=str,   default=LOG_PATH,        help="ログ CSV パス")
    p.add_argument("--resume",          type=str,   default="",              help="再開するチェックポイントのパス")

    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
