"""
PPO学習ログ可視化スクリプト
使い方: python plot_training.py [csvファイルのパス]
デフォルトは train_log.csv
"""

import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
import numpy as np

# ---- 設定 ----
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "train_log.csv"

PALETTE = {
    "policy":   "#5B8CFF",
    "value":    "#FF6B6B",
    "entropy":  "#4ECDC4",
    "reward":   "#FFD166",
    "winrate":  "#A78BFA",
    "evalmargin": "#A78BFA",
    "grid":     "#2a2a3a",
    "bg":       "#12121e",
    "panel":    "#1b1b2e",
    "text":     "#e0e0f0",
    "subtext":  "#8888aa",
}

# 評価指標の列名は train.py の変更履歴で変わってきた。
# 古いログ（勝率0〜1）と新しいログ（得点差、マイナスあり）の両方に対応する。
EVAL_COLUMN_CANDIDATES = [
    "eval_margin_vs_apex",   # 現行: (自分の得点 - 相手の得点) の平均
    "eval_score_vs_apex",    # 旧: 自分の得点の平均
    "win_rate_vs_greedy",    # 最古: 貪欲法に対する勝率(0〜1)
]

def moving_avg(series, window=10):
    return series.rolling(window, min_periods=1).mean()

def make_fig(title, color):
    fig, ax = plt.subplots(figsize=(12, 4.5), facecolor=PALETTE["bg"])
    fig.suptitle(title, fontsize=14, fontweight="bold", color=color, x=0.01, ha="left")
    ax.set_facecolor(PALETTE["panel"])
    ax.tick_params(colors=PALETTE["subtext"])
    ax.spines[:].set_color(PALETTE["grid"])
    ax.grid(color=PALETTE["grid"], linewidth=0.6, linestyle="--")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Iteration", color=PALETTE["subtext"], fontsize=9)
    return fig, ax

def find_eval_column(df: pd.DataFrame):
    """ログに含まれる評価指標の列名を優先順位に従って探す。無ければ None。"""
    for col in EVAL_COLUMN_CANDIDATES:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def plot(df: pd.DataFrame):
    eval_col = find_eval_column(df)
    iters = df["iter"]

    # ---- 1. Policy Loss ----
    fig, ax = make_fig("Policy Loss", PALETTE["policy"])
    ax.set_ylabel("Loss", color=PALETTE["subtext"], fontsize=9)
    ax.plot(iters, df["policy_loss"], color=PALETTE["policy"], alpha=0.35, linewidth=1)
    ax.plot(iters, moving_avg(df["policy_loss"]), color=PALETTE["policy"], linewidth=2, label="Moving Average")
    ax.legend(fontsize=8, labelcolor=PALETTE["subtext"], facecolor=PALETTE["panel"], edgecolor=PALETTE["grid"])
    plt.tight_layout()
    plt.show()

    # ---- 2. Value Loss (log scale) ----
    fig, ax = make_fig("Value Loss  (log scale)", PALETTE["value"])
    ax.set_ylabel("Loss", color=PALETTE["subtext"], fontsize=9)
    ax.semilogy(iters, df["value_loss"], color=PALETTE["value"], alpha=0.35, linewidth=1)
    ax.semilogy(iters, moving_avg(df["value_loss"]), color=PALETTE["value"], linewidth=2, label="Moving Average")
    ax.legend(fontsize=8, labelcolor=PALETTE["subtext"], facecolor=PALETTE["panel"], edgecolor=PALETTE["grid"])
    plt.tight_layout()
    plt.show()

    # ---- 3. Entropy ----
    fig, ax = make_fig("Entropy", PALETTE["entropy"])
    ax.set_ylabel("Entropy", color=PALETTE["subtext"], fontsize=9)
    ax.plot(iters, df["entropy"], color=PALETTE["entropy"], alpha=0.35, linewidth=1)
    ax.plot(iters, moving_avg(df["entropy"]), color=PALETTE["entropy"], linewidth=2, label="Moving Average")
    ax.legend(fontsize=8, labelcolor=PALETTE["subtext"], facecolor=PALETTE["panel"], edgecolor=PALETTE["grid"])
    plt.tight_layout()
    plt.show()

    # ---- 4. Mean Reward ----
    fig, ax = make_fig("Mean Reward  (Score Difference per Step)", PALETTE["reward"])
    ax.set_ylabel("Reward", color=PALETTE["subtext"], fontsize=9)
    rewards = df["mean_reward"]
    colors_bar = [PALETTE["reward"] if v >= 0 else PALETTE["value"] for v in rewards]
    ax.bar(iters, rewards, color=colors_bar, alpha=0.6, width=0.8)
    ax.plot(iters, moving_avg(rewards), color=PALETTE["reward"], linewidth=2, label="Moving Average")
    ax.axhline(0, color=PALETTE["subtext"], linewidth=0.8, linestyle=":")
    ax.legend(fontsize=8, labelcolor=PALETTE["subtext"], facecolor=PALETTE["panel"], edgecolor=PALETTE["grid"])
    plt.tight_layout()
    plt.show()

    # ---- 5. 評価指標 (eval_margin_vs_apex / 旧形式にも対応) ----
    if eval_col is not None:
        is_win_rate = eval_col == "win_rate_vs_greedy"
        title = "Win Rate vs Greedy" if is_win_rate else "Eval Score Margin vs Apex  (Self − Opponent)"

        fig, ax = make_fig(title, PALETTE["evalmargin"])
        ax.set_ylabel("Win Rate" if is_win_rate else "Score Margin", color=PALETTE["subtext"], fontsize=9)

        ev = df[eval_col].dropna()
        ev_iters = df.loc[ev.index, "iter"]
        ax.plot(ev_iters, ev, color=PALETTE["evalmargin"], alpha=0.4, linewidth=1)
        ax.plot(ev_iters, moving_avg(ev), color=PALETTE["evalmargin"], linewidth=2, label="Moving Average")

        if is_win_rate:
            ax.axhline(0.5, color=PALETTE["subtext"], linewidth=0.8, linestyle=":", label="50% baseline")
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        else:
            ax.axhline(0, color=PALETTE["subtext"], linewidth=0.8, linestyle=":", label="0 (Even)")

        ax.legend(fontsize=8, labelcolor=PALETTE["subtext"], facecolor=PALETTE["panel"], edgecolor=PALETTE["grid"])
        plt.tight_layout()
        plt.show()
    else:
        print("[INFO] 評価指標の列が見つからないか、値が全て空のため評価グラフはスキップします。")


if __name__ == "__main__":
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        print(f"[ERROR] ファイルが見つかりません: {CSV_PATH}")
        sys.exit(1)

    df.columns = df.columns.str.strip()
    print(f"読み込み完了: {len(df)} 行  /  列: {list(df.columns)}")
    plot(df)