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
  │    ・貪欲法 Bot と N 戦させる     │
  │    ・勝率をログに記録             │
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
from typing import Any, Dict, List, Optional, Tuple

import torch

from fafnir_env import (
    COLORS,
    GOLD,
    PENALTY_THRESHOLD,
    FafnirEnv,
)
from network import ALL_COLORS
from agent import PPOAgent

from dataclasses import dataclass, field

# =============================================================================
# ハイパーパラメータ（デフォルト値）
# =============================================================================
N_STEPS       = 512    # 1イテレーションで収集するステップ数
N_ITERS       = 2000   # 総イテレーション数
EVAL_INTERVAL = 50     # 評価頻度（イテレーション単位）
SAVE_INTERVAL = 100    # 保存頻度（イテレーション単位）
EVAL_GAMES    = 50     # 評価ゲーム数
WIN_BONUS     = 10.0   # ゲーム勝利ボーナス報酬
CHECKPOINT_DIR = "checkpoints"
LOG_PATH       = "train_log.csv"


# =============================================================================
# 貪欲法ボット（評価用対戦相手）
# =============================================================================
def greedy_bid(obs: Dict[str, Any]) -> List[str]:
    """
    捨て場の情報から色ランクを推定し、
    手元価値が低い色から1枚入札する貪欲法。
    評価時の対戦相手として使用する。
    """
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

from collections import Counter

def rule_based_bid(obs: Dict[str, Any]) -> List[str]:
    """
    ai_bot_apex.py の smart_bid() を train.py 用にラップしたもの。
    obs は env.get_obs() の戻り値。
    """
    hand     = obs["my_hand"]
    offer    = obs["offer"]
    forbidden = set(offer)

    if not hand:
        return []

    # observed_discards の代わりに捨て場情報を使う
    discard_pile = obs["trash_pile"]

    my_counts      = Counter(hand)
    discard_counts = Counter(discard_pile)

    def get_dynamic_score(c: str) -> float:
        if c == "gold":
            return 100.0
        if discard_counts[c] >= 3:
            return -10.0
        return (my_counts[c] * 2.0) - (discard_counts[c] * 3.0)

    all_colors = set(hand + discard_pile + offer)
    scores = {c: get_dynamic_score(c) for c in all_colors}

    normal_colors = [c for c in scores if c != "gold"]
    normal_colors.sort(key=lambda c: scores[c], reverse=True)

    keepers = set()
    if len(normal_colors) > 0 and scores[normal_colors[0]] > -2.0:
        keepers.add(normal_colors[0])
    if len(normal_colors) > 1 and scores[normal_colors[1]] > -2.0:
        keepers.add(normal_colors[1])

    ev_val = {}
    for c in all_colors:
        if c == "gold":
            ev_val[c] = 1.5
        elif c in keepers:
            ev_val[c] = 1.5
        else:
            ev_val[c] = -1.0

    offer_ev = sum(ev_val.get(c, 0.0) for c in offer)

    valid_stones  = [c for c in hand if c not in forbidden]
    valid_trash   = [c for c in valid_stones if ev_val.get(c, -1.0) == -1.0]
    valid_keepers = [c for c in valid_stones if ev_val.get(c, -1.0) == 1.5]

    # ゴミを最大投棄
    if valid_trash:
        if offer_ev + len(valid_trash) > 0.1:
            return valid_trash
        else:
            return []

    # 手札がKeeperと金のみの場合
    if offer_ev >= 2.0 and valid_keepers:
        valid_keepers.sort(key=lambda c: scores.get(c, 0))
        max_k = int((offer_ev - 0.5) / 1.5)
        if max_k > 0:
            bid_size = min(len(valid_keepers), max_k, max(1, len(offer)))
            return valid_keepers[:bid_size]

    return []


# =============================================================================
# Logger
# =============================================================================
class Logger:
    """
    学習ログを CSV に書き出す。
    イテレーションごとの loss・報酬・勝率を記録する。
    """

    def __init__(self, path: str):
        self.path = path
        # ヘッダを書く（上書きモード）
        with open(path, "w") as f:
            f.write("iter,elapsed_sec,policy_loss,value_loss,entropy,"
                    "mean_reward,win_rate_vs_greedy\n")

    def write(
        self,
        iter_i:            int,
        elapsed:           float,
        stats:             Dict[str, float],
        mean_reward:       float,
        win_rate:          Optional[float],
    ):
        win_str = f"{win_rate:.4f}" if win_rate is not None else ""
        line = (
            f"{iter_i},"
            f"{elapsed:.1f},"
            f"{stats.get('policy_loss', 0):.4f},"
            f"{stats.get('value_loss',  0):.4f},"
            f"{stats.get('entropy',     0):.4f},"
            f"{mean_reward:.4f},"
            f"{win_str}\n"
        )
        with open(self.path, "a") as f:
            f.write(line)


# =============================================================================
# Rollout（データ収集）
# =============================================================================
def collect_rollout(
    env:      FafnirEnv,
    agent:    PPOAgent,
    n_steps:  int,
    win_bonus: float,
    self_play: bool = False,
) -> Tuple[float, int]:

    total_reward = 0.0
    steps = 0

    if env.game is None or env.game.phase == "GAME_END":
        env.reset()

    while steps < n_steps:
        obs0 = env.get_obs(0)
        obs1 = env.get_obs(1)
        sv0  = env.get_state_vector(0)

        bid0, t0 = agent.select_action(obs0, sv0)

        if self_play:
            sv1  = env.get_state_vector(1)
            bid1, _ = agent.select_action(obs1, sv1)
        else:
            bid1 = rule_based_bid(obs1)

        obs_list, rewards, done, info = env.step([bid0, bid1])

        if info["round_end"]:
            adds = info.get("score_adds", [0, 0])
            step_reward = float(adds[0]) - float(adds[1])

            # ── ペナルティ計算 ──────────────────────────────
            # ラウンド終了時点の ranked から1位・2位色を取得
            ranked = info.get("ranked", [])
            first  = ranked[0][0] if len(ranked) > 0 else None
            second = ranked[1][0] if len(ranked) > 1 else None

            # ラウンド終了直前の自分の手元（obs0はstep前の観測）
            my_stones = obs0["my_hand"]

            penalty = 0.0
            from collections import Counter
            stone_counts = Counter(my_stones)

            for color, cnt in stone_counts.items():
                if color == "gold":
                    continue  # 金はペナルティなし

                if cnt >= PENALTY_THRESHOLD:
                    # 5枚以上保有 → 0点化ペナルティ
                    # 本来得られるはずだった点数を丸ごと失う損失として加算
                    if color == first:
                        penalty += cnt * 3.0
                    elif color == second:
                        penalty += cnt * 2.0
                    # その他色は元々-1点なので追加ペナルティなし

                elif color != first and color != second:
                    # -1点色を持ち続けたペナルティ
                    penalty += cnt * 1.0  # 1枚あたり1.0のペナルティ

            step_reward -= penalty

        else:
            step_reward = 0.0

        if done:
            if info.get("game_winner") == 0:
                step_reward += win_bonus
            else:
                step_reward -= win_bonus

        t0.reward = step_reward
        t0.done   = done
        agent.buffer.push(t0)

        total_reward += step_reward
        steps += 1

        if done:
            env.reset()

    return total_reward, steps

from dataclasses import dataclass, field

@dataclass
class RoundStep:
    """
    ラウンド中の1ターン分の記録。
    報酬はラウンド終了後に後付けする。
    """
    transition: Transition      # agent.py の Transition（reward は後で設定）
    bid_stones: List[str]       # このターンに入札した宝石リスト
    held_stones: List[str]      # このターン入札前の手元（obs0["my_hand"]）
    won_auction: bool           # このターンの競りに勝ったか


def _evaluate_bid_retroactively(
    step:        RoundStep,
    ranked:      List[Tuple[str, int]],
    adds:        List[int],
    turn_index:  int,    # ← 追加: ラウンド内の何ターン目か（0始まり）
    total_turns: int,    # ← 追加: ラウンドの総ターン数
) -> float:
    """
    ラウンド結果を見てから、そのターンの入札を採点する。
    終盤ターンほど評価値が大きくなる時間的重みを適用する。
    """
    first  = ranked[0][0] if len(ranked) > 0 else None
    second = ranked[1][0] if len(ranked) > 1 else None

    def color_value(color: str) -> float:
        if color == "gold":
            return 1.0
        if color == first:
            return 3.0
        if color == second:
            return 2.0
        return -1.0

    # ── 時間的重み ──────────────────────────────────────
    # turn_index=0（序盤）→ weight小
    # turn_index=total_turns-1（終盤）→ weight大
    # 例: 10ターンのラウンドなら
    #   1ターン目: weight = 0.2 + 0.8 * (0/9)  = 0.20
    #   5ターン目: weight = 0.2 + 0.8 * (4/9)  = 0.56
    #  10ターン目: weight = 0.2 + 0.8 * (9/9)  = 1.00
    if total_turns <= 1:
        time_weight = 1.0
    else:
        progress = turn_index / (total_turns - 1)  # 0.0〜1.0
        time_weight = 0.2 + 0.8 * progress         # 0.2〜1.0

    # ── 入札した石の評価 ──────────────────────────────
    reward = 0.0
    for stone in step.bid_stones:
        val = color_value(stone)
        if val < 0:
            reward += abs(val) * 0.5
        else:
            reward -= val * 0.5

    # ── 手元に持ち続けた石の評価 ──────────────────────
    from collections import Counter
    held_counts = Counter(step.held_stones)
    bid_counts  = Counter(step.bid_stones)

    for color, cnt in held_counts.items():
        kept = cnt - bid_counts.get(color, 0)
        if kept <= 0:
            continue
        val = color_value(color)
        if val > 0:
            reward += val * kept * 0.3
        else:
            reward -= abs(val) * kept * 0.3

    # ── 競りに勝ったボーナス ──────────────────────────
    if step.won_auction:
        reward += 0.5

    # ── 時間的重みを適用 ──────────────────────────────
    reward *= time_weight

    return reward


def collect_rollout_with_round_eval(
    env:       FafnirEnv,
    agent:     PPOAgent,
    n_steps:   int,
    win_bonus: float,
    self_play: bool = False,
) -> Tuple[float, int]:
    """
    ラウンド終了後に各ターンを遡って評価するrollout。
    """
    total_reward = 0.0
    steps = 0

    if env.game is None or env.game.phase == "GAME_END":
        env.reset()

    # ラウンド中の一時バッファ
    round_buffer: List[RoundStep] = []

    while steps < n_steps:
        obs0 = env.get_obs(0)
        obs1 = env.get_obs(1)
        sv0  = env.get_state_vector(0)

        bid0, t0 = agent.select_action(obs0, sv0)

        if self_play:
            sv1  = env.get_state_vector(1)
            bid1, _ = agent.select_action(obs1, sv1)
        else:
            bid1 = rule_based_bid(obs1)

        obs_list, rewards, done, info = env.step([bid0, bid1])

        # 競りに勝ったか判定（P0が勝者かどうか）
        won = (info.get("winner") == 0)

        # このターンをRoundBufferに一時保存（報酬は後付け）
        round_buffer.append(RoundStep(
            transition  = t0,
            bid_stones  = bid0,
            held_stones = obs0["my_hand"],
            won_auction = won,
        ))

        steps += 1

        # ── ラウンド終了時: 遡って評価 ────────────────────
        if info["round_end"] or done:
            ranked = info.get("ranked", [])
            adds   = info.get("score_adds", [0, 0])

            # ラウンド全体の相対得点（大きな報酬の基準）
            round_reward = float(adds[0]) - float(adds[1])
            total_turns = len(round_buffer) 

            for turn_index, rs in enumerate(round_buffer):
                # 各ターンの入札を遡って評価
                step_reward = _evaluate_bid_retroactively(
                    rs,
                    ranked,
                    adds,
                    turn_index  = turn_index,   # ← 追加
                    total_turns = total_turns,  # ← 追加
                )

                # ラウンド全体の結果も少し加味する
                step_reward += round_reward * 0.1

                rs.transition.reward = step_reward
                rs.transition.done   = done
                agent.buffer.push(rs.transition)
                total_reward += step_reward

            # ラウンドバッファをリセット
            round_buffer.clear()

            # ゲーム終了ボーナスは最後のステップにのみ付与
            if done:
                bonus = win_bonus if info.get("game_winner") == 0 else -win_bonus
                # Bufferの最後の遷移に追加
                if agent.buffer.transitions:
                    agent.buffer.transitions[-1].reward += bonus
                    total_reward += bonus
                env.reset()

    # ラウンド途中でn_stepsに達した場合、未評価分はそのままBufferに積む
    for rs in round_buffer:
        rs.transition.reward = 0.0
        rs.transition.done   = False
        agent.buffer.push(rs.transition)

    return total_reward, steps


# =============================================================================
# 評価（貪欲法 Bot との対戦）
# =============================================================================
def evaluate_vs_greedy(
    agent:      PPOAgent,
    n_games:    int = 50,
) -> float:
    """
    学習済みエージェントを P0、貪欲法を P1 として n_games 戦させ、
    エージェントの勝率を返す。
    """
    env = FafnirEnv()
    wins = 0

    for _ in range(n_games):
        env.reset()
        done = False

        while not done:
            obs0 = env.get_obs(0)
            obs1 = env.get_obs(1)
            sv0  = env.get_state_vector(0)

            # P0: 学習済みエージェント（deterministic モードで安定評価）
            bid0, _ = agent.select_action(obs0, sv0)

            # P1: 貪欲法
            bid1 = rule_based_bid(obs1) # greedy_bid(obs1)  # より単純な貪欲法も試せる

            _, _, done, info = env.step([bid0, bid1])

        if info.get("game_winner") == 0:
            wins += 1

    return wins / n_games

def evaluate_vs_rule_based_1000(
    agent:   PPOAgent,
    n_games: int = 50,
) -> Tuple[float, float, float]:
    """
    学習済みエージェントを P0、ルールベースを P1 として n_games 戦させる。
    1000点先取ルールで対戦し、双方の平均得点と勝率を返す。

    Returns
    -------
    avg_score_p0 : P0（学習エージェント）の平均最終得点
    avg_score_p1 : P1（ルールベース）の平均最終得点
    win_rate     : P0 の勝率
    """
    env = FafnirEnv(score_to_win=1000)  # 1000点先取ルール
    wins = 0
    total_score_p0 = 0
    total_score_p1 = 0

    for _ in range(n_games):
        env.reset()
        done = False

        while not done:
            obs0 = env.get_obs(0)
            obs1 = env.get_obs(1)
            sv0  = env.get_state_vector(0)

            bid0, _ = agent.select_action(obs0, sv0)
            bid1    = rule_based_bid(obs1)

            _, _, done, info = env.step([bid0, bid1])

        # ゲーム終了時の得点を記録
        final_score_p0 = env.game.players[0].score
        final_score_p1 = env.game.players[1].score
        total_score_p0 += final_score_p0
        total_score_p1 += final_score_p1

        if info.get("game_winner") == 0:
            wins += 1

    avg_score_p0 = total_score_p0 / n_games
    avg_score_p1 = total_score_p1 / n_games
    win_rate     = wins / n_games

    return avg_score_p0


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
    print(f"  checkpoint   : {args.checkpoint_dir}")
    print(f"  log          : {args.log_path}")
    print("=" * 60)

    # ── 初期化 ──
    env    = FafnirEnv()
    agent  = PPOAgent(
        gamma      = args.gamma,
        lam        = args.lam,
        clip_eps   = args.clip_eps,
        lr         = args.lr,
        epochs     = args.epochs,
        batch_size = args.batch_size,
        c1         = args.c1,
        c2         = args.c2,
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

    self_play   = False   # 現在のフェーズ管理フラグ
    win_rate    = None    # 直近の評価勝率

    # ── イテレーションループ ──
    for iter_i in range(1, args.n_iters + 1):

        # ── フェーズ切り替え判定 ──
        if not self_play:
            # 条件①: 勝率が閾値を超えた
            rate_ok = (win_rate is not None and win_rate >= args.phase_win_rate)
            # 条件②: 試合数が上限に達した
            iter_ok = (iter_i > args.phase_max_iter)

            if rate_ok or iter_ok:
                self_play = True
                reason = f"勝率{win_rate:.1%}" if rate_ok else f"{iter_i}iter到達"
                print(f"\n🔄 [iter {iter_i}] 自己対戦フェーズへ移行 （理由: {reason}）\n")

        # ── データ収集 ──
        total_reward, _ = collect_rollout_with_round_eval(
            env       = env,
            agent     = agent,
            n_steps   = args.n_steps,
            win_bonus = args.win_bonus,
            self_play = self_play,
        )
        mean_reward = total_reward / args.n_steps

        # 2. Buffer 末尾の状態価値をブートストラップ用に取得
        last_sv    = env.get_state_vector(0)
        last_x     = torch.tensor(last_sv, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            agent.net.eval()
            _, last_val = agent.net(last_x)
        last_value = last_val.item()

        # 3. PPO 更新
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
            )

        # 定期評価（ルールベース対戦の勝率を常に記録）
        if iter_i % args.eval_interval == 0:
            win_rate = evaluate_vs_greedy(agent, n_games=args.eval_games) #内部ではルールベース
            phase_str = "自己対戦" if self_play else "ルールベース"
            print(
                f"  ★ 評価 [iter {iter_i}] フェーズ={phase_str}"
                f"  vs ルールベース勝率: {win_rate:.1%}"
            )

            win_num = evaluate_vs_rule_based_1000(agent, n_games=args.eval_games) #内部ではルールベース
            print(
                f"  ★ 評価 [iter {iter_i}] フェーズ={phase_str}"
                f"  vs 1000点先取得点平均: {win_num}"
            )

        # 6. ログ記録
        logger.write(
            iter_i      = iter_i,
            elapsed     = elapsed,
            stats       = stats,
            mean_reward = mean_reward,
            win_rate    = win_rate,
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
    p.add_argument("--c2",         type=float, default=0.01,  help="entropy_bonus 係数")

    # ファイルパス
    p.add_argument("--checkpoint-dir", type=str, default=CHECKPOINT_DIR, help="チェックポイント保存先")
    p.add_argument("--log-path",       type=str, default=LOG_PATH,       help="ログ CSV パス")
    p.add_argument("--resume",         type=str, default="",             help="再開するチェックポイントのパス")

    p.add_argument("--phase-win-rate", type=float, default=0.75,help="自己対戦に移行する勝率閾値(デフォルト75%%)")
    p.add_argument("--phase-max-iter", type=int,   default=500, help="強制的に自己対戦に移行するiter数(デフォルト500)")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
