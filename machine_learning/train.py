"""
train.py
ファフニル強化学習 自己対戦トレーニングループ。

=============================================================================
■ 設計の概要
=============================================================================

【自己対戦 (Self-Play) とは】
  同じネットワークを P0 と P1 の両方として動かし、
  自分自身との対戦データで学習する手法。
  外部の対戦相手が不要で、エージェントが強くなるほど
  対戦相手も強くなるため、継続的に難しい問題を学習できる。

【学習の流れ（1イテレーション）】

  ┌─────────────────────────────────┐
  │ 1. Rollout (N_STEPS ステップ)    │
  │    ・両プレイヤーが act() で行動   │
  │    ・報酬を環境から受け取る        │
  │    ・P0 の遷移を Buffer に蓄積    │
  └────────────────┬────────────────┘
                   │
  ┌────────────────▼────────────────┐
  │ 2. update()                     │
  │    ・GAE で Advantage 計算        │
  │    ・PPO-Clip で方策を更新        │
  │    ・Buffer をクリア              │
  └────────────────┬────────────────┘
                   │
  ┌────────────────▼────────────────┐
  │ 3. 定期評価 (EVAL_INTERVAL ごと) │
  │    ・Apex EV Maximizer(ルール    │
  │      ベース) と N 戦させる       │
  │      (EVAL_SCORE_TO_WIN 点先取) │
  │    ・平均得点差(自分-相手)を記録 │
  └────────────────┬────────────────┘
                   │
  ┌────────────────▼────────────────┐
  │ 4. チェックポイント保存            │
  │    (SAVE_INTERVAL ごと)          │
  └─────────────────────────────────┘

【報酬設計】
  ターン中間: 0（ラウンド終了時のみ報酬を与える）
  ラウンド終了: P0 の獲得点数 - P1 の獲得点数（相対報酬）
  ゲーム終了ボーナス: 勝利 +WIN_BONUS / 敗北 -WIN_BONUS

  相対報酬にする理由:
    両プレイヤーが高得点を取っても片方が勝つゲームなので、
    絶対的な点数より「相手より何点多く取ったか」を最大化させる。

【N_STEPS ロールアウトについて】
  エピソード（ゲーム1試合）単位ではなく固定ステップ数で
  Buffer を区切る。こうすることで:
  - 長いゲームでも定期的に更新できる
  - バッファサイズが一定で安定した学習ができる
  ゲーム途中で切り捨てた場合は last_value で V(s) をブートストラップ。

=============================================================================
■ ハイパーパラメータ
=============================================================================

  N_STEPS      = 512   1イテレーションあたりの収集ステップ数
  N_ITERS      = 2000  総イテレーション数
  EVAL_INTERVAL= 50    何イテレーションごとに評価するか
  SAVE_INTERVAL= 100   何イテレーションごとに保存するか
  EVAL_GAMES   = 50    評価時の対戦ゲーム数
  WIN_BONUS    = 10    ゲーム勝利/敗北のボーナス報酬
  C2_START     = 0.05  entropy_bonus 係数の学習開始時の値
  C2_END       = 0.01  entropy_bonus 係数の学習終了時の値（線形にゆっくり減衰）

=============================================================================
■ 依存ライブラリ
=============================================================================
  pip install torch
"""

from __future__ import annotations

import argparse
import os
import random
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import torch

from fafnir_env import (
    GOLD,
    FafnirEnv,
)
from agent import PPOAgent

# =============================================================================
# ハイパーパラメータ（デフォルト値）
# =============================================================================
N_STEPS       = 512    # 1イテレーションで収集するステップ数
N_ITERS       = 2000   # 総イテレーション数
EVAL_INTERVAL = 50     # 評価頻度（イテレーション単位）
SAVE_INTERVAL = 100    # 保存頻度（イテレーション単位）
EVAL_GAMES    = 50     # 評価ゲーム数
EVAL_SCORE_TO_WIN = 1000  # 評価ゲームの先取点数（本番サーバーと同じ設定）
# 学習ロールアウト用の先取点数。fafnir_env.SCORE_TO_WIN（現在1000）をそのまま使うと
# 1ゲームが平均500ターン超かかり、n_steps=512のロールアウト内でゲームが終わらず
# score/round が数百〜千超まで際限なく増え続ける。これが BatchNorm の入力正規化
# 統計（my_score/opp_score/round の次元）を破壊し、value_loss が数百万〜数十億に
# 発散する原因になっていたため、短いエピソードで頻繁に完結するよう明示的に分離する。
TRAIN_SCORE_TO_WIN = 40
WIN_BONUS     = 10.0   # ゲーム勝利ボーナス報酬
# entropy_bonus 係数(c2)のスケジュール。学習序盤は高めにして探索を促し、
# 終盤に向けて線形にゆっくり下げる（c2一定だとentropyが早期に収束しやすいため）。
C2_START      = 0.05   # 学習開始時の c2
C2_END        = 0.01   # 学習終了時の c2
CHECKPOINT_DIR = "checkpoints"
LOG_PATH       = "train_log.csv"


# =============================================================================
# Apex EV Maximizer（評価用対戦相手）
# clients/ai_bot_ohashi1.py の get_dynamic_score()/smart_bid() を
# FafnirEnv の obs 形式に移植したもの。ロジックは変更していない。
# =============================================================================
def _apex_dynamic_score(c: str, my_counts: Counter, discard_counts: Counter) -> float:
    """
    その色が最終的に1位/2位になれるポテンシャルを採点する。
    """
    if c == GOLD:
        return 100.0  # 金は別格
    if discard_counts[c] >= 3:
        return -10.0  # 捨て場に多い = 他人が持っていない = 暴落確定
    return (my_counts[c] * 2.0) - (discard_counts[c] * 3.0)


def apex_bid(obs: Dict[str, Any]) -> List[str]:
    """
    Apex EV Maximizer: ゴミの最大投棄 + 高EVオファーへの最小限のKeeper支払いで入札する。
    評価時の対戦相手として使用する。
    """
    hand = obs["my_hand"]
    if not hand:
        return []

    offer_list = list(obs.get("offer") or [])
    forbidden = set(offer_list)
    trash_pile = list(obs.get("trash_pile") or [])
    discard_counts = Counter(obs.get("trash") or {})
    my_counts = Counter(hand)

    # 1. すべての色（手札＋捨て場＋場）のポテンシャルを評価
    all_colors = set(hand) | set(trash_pile) | set(offer_list)
    scores = {c: _apex_dynamic_score(c, my_counts, discard_counts) for c in all_colors}

    # 2. 手札の保護対象（Keeper）を決定する（上位2色、ただし死んでいる色は除く）
    normal_colors = [c for c in scores if c != GOLD]
    normal_colors.sort(key=lambda c: scores[c], reverse=True)
    keepers = set()
    if len(normal_colors) > 0 and scores[normal_colors[0]] > -2.0:
        keepers.add(normal_colors[0])
    if len(normal_colors) > 1 and scores[normal_colors[1]] > -2.0:
        keepers.add(normal_colors[1])

    # 3. EV計算用の価値マッピング（金・Keeper = +1.5点 / それ以外 = -1.0点）
    ev_val = {c: (1.5 if (c == GOLD or c in keepers) else -1.0) for c in all_colors}

    # 4. オファー（場）の合計期待値
    offer_ev = sum(ev_val[c] for c in offer_list)

    # 5. 入札候補（禁じられた色を除外）
    valid_stones = [c for c in hand if c not in forbidden]
    valid_trash = [c for c in valid_stones if ev_val[c] == -1.0]
    valid_keepers = [c for c in valid_stones if ev_val[c] == 1.5]

    # 6. ゴミの最大投棄ロジック
    if valid_trash:
        if offer_ev + len(valid_trash) > 0.1:
            return valid_trash
        return []

    # 7. Keeperと金のみの場合: 場が高EVならKeeperを最小限支払って取りに行く
    if offer_ev >= 2.0 and valid_keepers:
        valid_keepers.sort(key=lambda c: scores.get(c, 0))
        max_k = int((offer_ev - 0.5) / 1.5)
        if max_k > 0:
            bid_size = min(len(valid_keepers), max_k, max(1, len(offer_list)))
            return valid_keepers[:bid_size]

    return []


# =============================================================================
# Logger
# =============================================================================
class Logger:
    """
    学習ログを CSV に書き出す。
    イテレーションごとの loss・報酬・評価得点差を記録する。
    """

    def __init__(self, path: str):
        self.path = path
        # ヘッダを書く（上書きモード）
        with open(path, "w") as f:
            f.write("iter,elapsed_sec,policy_loss,value_loss,entropy,"
                    "mean_reward,eval_margin_vs_apex\n")

    def write(
        self,
        iter_i:            int,
        elapsed:           float,
        stats:             Dict[str, float],
        mean_reward:       float,
        eval_margin:       Optional[float],
    ):
        eval_str = f"{eval_margin:.2f}" if eval_margin is not None else ""
        line = (
            f"{iter_i},"
            f"{elapsed:.1f},"
            f"{stats.get('policy_loss', 0):.4f},"
            f"{stats.get('value_loss',  0):.4f},"
            f"{stats.get('entropy',     0):.4f},"
            f"{mean_reward:.4f},"
            f"{eval_str}\n"
        )
        with open(self.path, "a") as f:
            f.write(line)


# =============================================================================
# Rollout（データ収集）
# =============================================================================
def collect_rollout(
    env:    FafnirEnv,
    agent:  PPOAgent,
    n_steps: int,
    win_bonus: float,
) -> Tuple[float, int]:
    """
    n_steps ステップ分の対戦データを収集して agent.buffer に積む。

    自己対戦なので P0・P1 ともに同じネットワークで行動する。
    Buffer には P0 視点の遷移のみ記録する
    （P1 も記録したい場合は後述のコメントを参照）。

    Returns
    -------
    total_reward : P0 が今回の rollout で得た累計報酬
    steps_done   : 実際に収集したステップ数（n_steps と同じ）
    """

    total_reward = 0.0
    steps = 0

    # ゲームが終わっていたらリセット
    if env.game is None or env.game.phase == "GAME_END":
        env.reset()

    while steps < n_steps:
        obs0 = env.get_obs(0)
        obs1 = env.get_obs(1)
        sv0  = env.get_state_vector(0)
        sv1  = env.get_state_vector(1)

        # 両プレイヤーが行動を選択
        bid0, t0 = agent.select_action(obs0, sv0)
        bid1, _  = agent.select_action(obs1, sv1)

        obs_list, rewards, done, info = env.step([bid0, bid1])

        # ── 報酬の設計 ──
        # ラウンド終了時のみ相対報酬を与える（中間は0）
        # 相対報酬: P0 の獲得点 - P1 の獲得点
        if info["round_end"]:
            adds = info.get("score_adds", [0, 0])
            step_reward = float(adds[0]) - float(adds[1])
        else:
            step_reward = 0.0

        # ゲーム終了ボーナス
        if done:
            if info.get("game_winner") == 0:
                step_reward += win_bonus
            else:
                step_reward -= win_bonus

        # GAE の伝播はラウンド単位で打ち切る（手札・オファーがリセットされる
        # サブエピソード境界のため）。ゲーム終了は必ずラウンド終了と同時に
        # 起こるので、round_end だけを見れば両方をカバーできる。
        t0.reward = step_reward
        t0.done   = info["round_end"]
        agent.buffer.push(t0)

        total_reward += step_reward
        steps += 1

        if done:
            env.reset()

    return total_reward, steps


# =============================================================================
# 評価（Apex EV Maximizer との対戦）
# =============================================================================
def evaluate_vs_apex(
    agent:        PPOAgent,
    n_games:      int = 50,
    score_to_win: int = EVAL_SCORE_TO_WIN,
) -> float:
    """
    学習済みエージェントを P0、Apex EV Maximizer（ルールベース）を P1 として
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

            # P0: 学習中のエージェント（現在の方策でサンプリング）
            bid0, _ = agent.select_action(obs0, sv0)

            # P1: Apex EV Maximizer（ルールベース）
            bid1 = apex_bid(obs1)

            _, _, done, info = env.step([bid0, bid1])

        # done=True は必ず round_end と同時に立つので、この時点の scores が
        # ゲーム終了時点での最終スコア
        scores = info["scores"]
        total_margin += scores[0] - scores[1]

    return total_margin / n_games


# =============================================================================
# entropy_bonus 係数(c2)のスケジュール
# =============================================================================
def entropy_coef_schedule(iter_i: int, n_iters: int, c2_start: float, c2_end: float) -> float:
    """
    現在のイテレーションに応じた c2 を線形補間で求める。
    iter_i=1 で c2_start、iter_i=n_iters で c2_end になるように、
    学習の進み具合 (0.0〜1.0) に応じて線形にゆっくり下げる。
    """
    if n_iters <= 1:
        return c2_end
    progress = (iter_i - 1) / (n_iters - 1)
    progress = min(max(progress, 0.0), 1.0)
    return c2_start + (c2_end - c2_start) * progress


# =============================================================================
# チェックポイント保存
# =============================================================================
def save_checkpoint(agent: PPOAgent, iter_i: int, checkpoint_dir: str):
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"model_iter{iter_i:05d}.pt")
    agent.save(path)


# =============================================================================
# メイン学習ループ
# =============================================================================
def train(args: argparse.Namespace):
    print("=" * 60)
    print("  ファフニル PPO 自己対戦トレーニング")
    print("=" * 60)
    print(f"  N_STEPS      : {args.n_steps}")
    print(f"  N_ITERS      : {args.n_iters}")
    print(f"  EVAL_INTERVAL: {args.eval_interval}")
    print(f"  SAVE_INTERVAL: {args.save_interval}")
    print(f"  EVAL_GAMES   : {args.eval_games}")
    print(f"  WIN_BONUS    : {args.win_bonus}")
    print(f"  C2 (entropy) : {args.c2_start} → {args.c2_end}（線形減衰）")
    print(f"  checkpoint   : {args.checkpoint_dir}")
    print(f"  log          : {args.log_path}")
    print("=" * 60)

    # ── 初期化 ──
    env    = FafnirEnv(score_to_win=TRAIN_SCORE_TO_WIN)
    agent  = PPOAgent(
        gamma      = args.gamma,
        lam        = args.lam,
        clip_eps   = args.clip_eps,
        lr         = args.lr,
        epochs     = args.epochs,
        batch_size = args.batch_size,
        c1         = args.c1,
        c2         = args.c2_start,
    )
    logger = Logger(args.log_path)

    # 既存のチェックポイントがあればロード
    if args.resume:
        if os.path.exists(args.resume):
            agent.load(args.resume)
            print(f"[train] resumed from: {args.resume}")
        else:
            print(f"[train] WARNING: resume path not found: {args.resume}")

    env.reset()
    start_time = time.time()

    # ── イテレーションループ ──
    for iter_i in range(1, args.n_iters + 1):

        # 1. データ収集
        total_reward, _ = collect_rollout(
            env       = env,
            agent     = agent,
            n_steps   = args.n_steps,
            win_bonus = args.win_bonus,
        )
        mean_reward = total_reward / args.n_steps

        # 2. Buffer 末尾の状態価値をブートストラップ用に取得
        last_sv    = env.get_state_vector(0)
        last_x     = torch.tensor(last_sv, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            agent.net.eval()
            _, last_val = agent.net(last_x)
        last_value = last_val.item()

        # 3. PPO 更新（entropy_bonus 係数 c2 は序盤高め→終盤ゆっくり低めのスケジュールで毎回更新）
        agent.c2 = entropy_coef_schedule(iter_i, args.n_iters, args.c2_start, args.c2_end)
        stats = agent.update(last_value=last_value)

        # 4. 進捗表示
        elapsed = time.time() - start_time
        if iter_i % 10 == 0 or iter_i == 1:
            print(
                f"[iter {iter_i:5d}/{args.n_iters}]"
                f"  {elapsed:7.1f}s"
                f"  reward={mean_reward:+.3f}"
                f"  policy_loss={stats.get('policy_loss', 0):+.4f}"
                f"  value_loss={stats.get('value_loss', 0):.2f}"
                f"  entropy={stats.get('entropy', 0):.3f}"
                f"  c2={agent.c2:.4f}"
            )

        # 5. 定期評価
        eval_margin = None
        if iter_i % args.eval_interval == 0:
            eval_margin = evaluate_vs_apex(agent, n_games=args.eval_games)
            print(
                f"  ★ 評価 [iter {iter_i}]"
                f"  vs Apex EV Maximizer（{EVAL_SCORE_TO_WIN}点先取×{args.eval_games}戦）"
                f"  平均得点差(自分-相手): {eval_margin:+.1f}"
            )

        # 6. ログ記録
        logger.write(
            iter_i      = iter_i,
            elapsed     = elapsed,
            stats       = stats,
            mean_reward = mean_reward,
            eval_margin = eval_margin,
        )

        # 7. チェックポイント保存
        if iter_i % args.save_interval == 0:
            save_checkpoint(agent, iter_i, args.checkpoint_dir)

    # ── 最終保存 ──
    save_checkpoint(agent, args.n_iters, args.checkpoint_dir)
    total_time = time.time() - start_time
    print(f"\n✅ 学習完了  総時間: {total_time:.1f}s")
    print(f"   最終チェックポイント: {args.checkpoint_dir}/model_iter{args.n_iters:05d}.pt")
    print(f"   ログ: {args.log_path}")


# =============================================================================
# エントリーポイント
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fafnir PPO 自己対戦トレーニング")

    # 学習スケジュール
    p.add_argument("--n-steps",       type=int,   default=N_STEPS,       help="1イテレーションのステップ数")
    p.add_argument("--n-iters",       type=int,   default=N_ITERS,       help="総イテレーション数")
    p.add_argument("--eval-interval", type=int,   default=EVAL_INTERVAL, help="評価頻度（イテレーション）")
    p.add_argument("--save-interval", type=int,   default=SAVE_INTERVAL, help="保存頻度（イテレーション）")
    p.add_argument("--eval-games",    type=int,   default=EVAL_GAMES,    help="評価ゲーム数")
    p.add_argument("--win-bonus",     type=float, default=WIN_BONUS,     help="ゲーム勝利ボーナス報酬")

    # PPO ハイパーパラメータ
    p.add_argument("--gamma",      type=float, default=0.99,  help="割引率")
    p.add_argument("--lam",        type=float, default=0.95,  help="GAE の λ")
    p.add_argument("--clip-eps",   type=float, default=0.2,   help="PPO クリップ幅")
    p.add_argument("--lr",         type=float, default=3e-4,  help="Adam 学習率")
    p.add_argument("--epochs",     type=int,   default=4,     help="1バッファあたりの更新回数")
    p.add_argument("--batch-size", type=int,   default=64,    help="ミニバッチサイズ")
    p.add_argument("--c1",         type=float, default=0.5,   help="value_loss 係数")
    p.add_argument("--c2-start",   type=float, default=C2_START, help="entropy_bonus 係数の学習開始時の値")
    p.add_argument("--c2-end",     type=float, default=C2_END,   help="entropy_bonus 係数の学習終了時の値（線形減衰の終点）")

    # ファイルパス
    p.add_argument("--checkpoint-dir", type=str, default=CHECKPOINT_DIR, help="チェックポイント保存先")
    p.add_argument("--log-path",       type=str, default=LOG_PATH,       help="ログ CSV パス")
    p.add_argument("--resume",         type=str, default="",             help="再開するチェックポイントのパス")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
