"""
arena.py
エージェント同士を fafnir_env 上でローカル対戦させ、勝敗結果と統計値を出力する。
サーバー（server.py）を経由しないため高速に多数の対戦を回せる。

=============================================================================
■ 使えるエージェント指定（--p0 / --p1）
=============================================================================
  ppo:<path>   machine_learning の FafnirNet チェックポイント
               例: ppo:machine_learning/checkpoints/checkpoints_ver3/model_iter02000.pt
  dqn:<path>   dqn の QNet チェックポイント
               例: dqn:dqn/checkpoints/dqn_step0200000.pt
  apex         Apex EV Maximizer（machine_learning/train.py のルールベースbot）
  greedy       貪欲法（fafnir_env.py の動作確認用botと同じロジック）
  random       ランダム入札（合法な宝石から0〜2個をランダムに選ぶ）

=============================================================================
■ 実行例（project/ ディレクトリで実行）
=============================================================================
  # PPO vs DQN を100戦
  python arena.py --p0 ppo:machine_learning/checkpoints/checkpoints_ver3/model_iter02000.pt
                  --p1 dqn:dqn/checkpoints/dqn_step0200000.pt --games 100

  # DQN vs ルールベースを短いゲーム（100点先取）で200戦
  python arena.py --p0 dqn:dqn/checkpoints/dqn_step0200000.pt --p1 apex ^
                  --games 200 --score-to-win 100

  # 1ゲームごとの結果をCSVにも保存
  python arena.py --p0 apex --p1 greedy --games 100 --csv arena_result.csv

=============================================================================
■ 座席（P0/P1）の入れ替えについて
=============================================================================
  fafnir_env はラウンド開始時のケアテーカーが P0 固定になる等、
  座席によってわずかな非対称性がある。公平な比較のため、デフォルトでは
  1ゲームごとに両エージェントの座席を入れ替える（--no-swap で無効化）。
  統計は座席ではなくエージェント単位で集計する。
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

# ── machine_learning / dqn のモジュールを利用する ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "machine_learning"))
sys.path.insert(0, os.path.join(BASE_DIR, "dqn"))

from fafnir_env import (  # noqa: E402
    COLORS,
    GOLD,
    PENALTY_THRESHOLD,
    FafnirEnv,
)

# エージェント: (obs, state_vec) -> 入札する宝石リスト
AgentFn = Callable[[Dict[str, Any], List[float]], List[str]]

# 1ゲームの上限ターン数（万一の無限ループ対策。通常は到達しない）
MAX_TURNS_PER_GAME = 100_000


# =============================================================================
# ルールベースエージェント
# =============================================================================
def greedy_bid(obs: Dict[str, Any], _sv: List[float]) -> List[str]:
    """
    貪欲法: -1点になりそうな色を1枚だけ入札する。
    fafnir_env.py の __main__ ブロックの greedy_bid() と同じロジック。
    """
    hand = obs["my_hand"]
    trash = obs["trash"]
    offer_set = set(obs["offer"])

    non_gold_trash = {c: trash.get(c, 0) for c in COLORS}
    ranked = sorted(non_gold_trash, key=lambda c: (-non_gold_trash[c], COLORS.index(c)))
    first = ranked[0] if ranked else None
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

    candidates = [g for g in hand if g not in offer_set]
    candidates.sort(key=lambda g: (hold_value(g), COLORS.index(g) if g in COLORS else -1))
    return [candidates[0]] if candidates else []


def random_bid(obs: Dict[str, Any], _sv: List[float]) -> List[str]:
    """ランダム入札: 合法な宝石から0〜2個をランダムに選ぶ。"""
    offer_set = set(obs["offer"])
    candidates = [g for g in obs["my_hand"] if g not in offer_set]
    if not candidates:
        return []
    k = random.randint(0, min(2, len(candidates)))
    return random.sample(candidates, k)


# =============================================================================
# エージェントの生成
# =============================================================================
def make_agent(spec: str, stochastic: bool) -> AgentFn:
    """
    エージェント指定文字列から (obs, state_vec) -> bid の関数を作る。

    stochastic=True の場合、PPOは方策からサンプリング、DQNは ε=0.05 の
    ε-greedy で行動する（デフォルトは両者とも決定論的）。
    """
    if spec == "greedy":
        return greedy_bid

    if spec == "random":
        return random_bid

    if spec == "apex":
        from train import apex_bid  # machine_learning/train.py の評価用ルールベースbot

        return lambda obs, _sv: apex_bid(obs)

    if spec.startswith("ppo:"):
        from network import FafnirNet

        path = spec[len("ppo:"):]
        if not os.path.exists(path):
            raise FileNotFoundError(f"PPOチェックポイントが見つかりません: {path}")
        net = FafnirNet()
        net.load(path)
        net.eval()

        def ppo_agent(obs: Dict[str, Any], sv: List[float]) -> List[str]:
            bid, _lp, _v = net.act(
                state_vec=sv,
                hand=obs["my_hand"],
                offer=obs["offer"],
                deterministic=not stochastic,
            )
            return bid

        return ppo_agent

    if spec.startswith("dqn:"):
        from dqn_network import QNet

        path = spec[len("dqn:"):]
        if not os.path.exists(path):
            raise FileNotFoundError(f"DQNチェックポイントが見つかりません: {path}")
        net = QNet()
        net.load(path)
        net.eval()
        epsilon = 0.05 if stochastic else 0.0

        def dqn_agent(obs: Dict[str, Any], sv: List[float]) -> List[str]:
            bid, _action = net.act(
                state_vec=sv,
                hand=obs["my_hand"],
                offer=obs["offer"],
                epsilon=epsilon,
            )
            return bid

        return dqn_agent

    raise ValueError(
        f"不明なエージェント指定: {spec}\n"
        f"  使用可能: ppo:<path> / dqn:<path> / apex / greedy / random"
    )


# =============================================================================
# 1ゲームの実行
# =============================================================================
def play_game(
    env: FafnirEnv,
    agents: List[AgentFn],
) -> Tuple[Optional[int], List[int], int, int]:
    """
    agents[0] を P0、agents[1] を P1 として1ゲーム対戦させる。

    Returns
    -------
    winner : 勝者の座席インデックス（0/1）。上限ターン到達時はスコアで判定
    scores : ゲーム終了時の [P0スコア, P1スコア]
    rounds : プレイしたラウンド数
    turns  : プレイした総ターン数
    """
    env.reset()
    done = False
    info: Dict[str, Any] = {}
    turns = 0

    while not done and turns < MAX_TURNS_PER_GAME:
        obs0 = env.get_obs(0)
        obs1 = env.get_obs(1)
        sv0 = env.get_state_vector(0)
        sv1 = env.get_state_vector(1)

        bids = [agents[0](obs0, sv0), agents[1](obs1, sv1)]
        _, _, done, info = env.step(bids)
        turns += 1

    scores = [env.game.players[0].score, env.game.players[1].score]

    if done:
        winner = info["game_winner"]
    else:
        # 上限ターン到達（通常起こらない）: スコアの高い方を勝者とする
        winner = 0 if scores[0] >= scores[1] else 1

    rounds = info.get("round", env.game.round)
    return winner, scores, rounds, turns


# =============================================================================
# 統計ヘルパー
# =============================================================================
def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0

def stdev(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

def win_rate_ci95(wins: int, n: int) -> Tuple[float, float, float]:
    """勝率と正規近似による95%信頼区間 (rate, lower, upper) を返す。"""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = wins / n
    half = 1.96 * math.sqrt(p * (1.0 - p) / n)
    return p, max(0.0, p - half), min(1.0, p + half)


# =============================================================================
# 対戦ループ + 統計出力
# =============================================================================
def run_matches(args: argparse.Namespace):
    labels = [args.p0, args.p1]
    print("=" * 64)
    print("  ファフニル ローカル対戦アリーナ (fafnir_env)")
    print("=" * 64)
    print(f"  エージェントA : {labels[0]}")
    print(f"  エージェントB : {labels[1]}")
    print(f"  対戦数        : {args.games}")
    print(f"  先取点        : {args.score_to_win}")
    print(f"  座席入れ替え  : {'なし' if args.no_swap else 'あり（1ゲームごと）'}")
    print(f"  行動選択      : {'確率的' if args.stochastic else '決定論的'}")
    if args.seed is not None:
        print(f"  乱数シード    : {args.seed}")
    print("=" * 64)

    if args.seed is not None:
        random.seed(args.seed)
        try:
            import torch
            torch.manual_seed(args.seed)
        except ImportError:
            pass

    agent_a = make_agent(args.p0, args.stochastic)
    agent_b = make_agent(args.p1, args.stochastic)

    env = FafnirEnv(score_to_win=args.score_to_win)

    # エージェント単位の集計（0=A, 1=B）
    wins = [0, 0]
    seat_games = [[0, 0], [0, 0]]   # seat_games[agent][seat] = 座席ごとの対戦数
    seat_wins = [[0, 0], [0, 0]]    # seat_wins[agent][seat]  = 座席ごとの勝利数
    score_sums = [0.0, 0.0]
    margins: List[float] = []       # Aのスコア - Bのスコア（1ゲームごと）
    rounds_list: List[float] = []
    turns_list: List[float] = []

    csv_f = None
    if args.csv:
        csv_f = open(args.csv, "w", encoding="utf-8")
        csv_f.write("game,agent_p0,winner,score_a,score_b,rounds,turns\n")

    start = time.time()

    try:
        for g in range(1, args.games + 1):
            # 座席の決定: 偶数ゲームは A が P0、奇数ゲームは B が P0（swap有効時）
            swap = (not args.no_swap) and (g % 2 == 0)
            seat_agents = [agent_b, agent_a] if swap else [agent_a, agent_b]
            # seat_owner[座席] = そのゲームでその座席に座るエージェント番号（0=A, 1=B）
            seat_owner = [1, 0] if swap else [0, 1]

            winner_seat, scores, rounds, turns = play_game(env, seat_agents)
            winner_agent = seat_owner[winner_seat]

            wins[winner_agent] += 1
            for seat in range(2):
                a = seat_owner[seat]
                seat_games[a][seat] += 1
                score_sums[a] += scores[seat]
            seat_wins[winner_agent][winner_seat] += 1

            score_a = scores[0] if not swap else scores[1]
            score_b = scores[1] if not swap else scores[0]
            margins.append(float(score_a - score_b))
            rounds_list.append(float(rounds))
            turns_list.append(float(turns))

            if csv_f:
                csv_f.write(
                    f"{g},{'B' if swap else 'A'},{'AB'[winner_agent]},"
                    f"{score_a},{score_b},{rounds},{turns}\n"
                )

            if g % args.progress_interval == 0 or g == args.games:
                elapsed = time.time() - start
                print(
                    f"[{g:4d}/{args.games}]  A {wins[0]}勝 - B {wins[1]}勝"
                    f"  ({elapsed:.1f}s, {g / elapsed:.1f} games/s)"
                )
    finally:
        if csv_f:
            csv_f.close()

    # ── 統計サマリ ──
    n = args.games
    elapsed = time.time() - start

    print()
    print("=" * 64)
    print("  結果サマリ")
    print("=" * 64)
    for i, label in enumerate(labels):
        rate, lo, hi = win_rate_ci95(wins[i], n)
        print(f"  {'AB'[i]}: {label}")
        print(f"     勝利数   : {wins[i]} / {n}")
        print(f"     勝率     : {rate * 100:.1f}%  (95%信頼区間: {lo * 100:.1f}%〜{hi * 100:.1f}%)")
        print(f"     平均スコア: {score_sums[i] / n:.1f}")
        if not args.no_swap:
            for seat in range(2):
                sg = seat_games[i][seat]
                sw = seat_wins[i][seat]
                seat_rate = (sw / sg * 100) if sg > 0 else 0.0
                print(f"     P{seat}着席時: {sw}勝 / {sg}戦 ({seat_rate:.1f}%)")
    print(f"  平均得点差 (A - B): {mean(margins):+.1f} ± {stdev(margins):.1f}")
    print(f"  平均ラウンド数    : {mean(rounds_list):.1f}")
    print(f"  平均ターン数      : {mean(turns_list):.1f}")
    print(f"  総時間            : {elapsed:.1f}s ({n / elapsed:.1f} games/s)")
    if args.csv:
        print(f"  ゲームごとの結果  : {args.csv}")


# =============================================================================
# エントリーポイント
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="fafnir_env 上でエージェント同士をローカル対戦させて統計を出す",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--p0", required=True,
                   help="エージェントA の指定\n"
                        "  ppo:<path> / dqn:<path> / apex / greedy / random")
    p.add_argument("--p1", required=True,
                   help="エージェントB の指定（形式は --p0 と同じ）")
    p.add_argument("--games",        type=int, default=100,  help="対戦ゲーム数（デフォルト100）")
    p.add_argument("--score-to-win", type=int, default=1000, help="先取点（デフォルト1000 = 本番サーバーと同じ）")
    p.add_argument("--no-swap",      action="store_true",
                   help="1ゲームごとの座席入れ替えを無効化（常にAがP0）")
    p.add_argument("--stochastic",   action="store_true",
                   help="決定論的行動の代わりに、PPOはサンプリング / DQNはε=0.05で行動する")
    p.add_argument("--seed",         type=int, default=None, help="乱数シード（再現用）")
    p.add_argument("--csv",          type=str, default="",   help="1ゲームごとの結果を書き出すCSVパス")
    p.add_argument("--progress-interval", type=int, default=10, help="途中経過の表示間隔（ゲーム数）")
    return p.parse_args()


if __name__ == "__main__":
    run_matches(parse_args())
