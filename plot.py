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
    "grid":     "#2a2a3a",
    "bg":       "#12121e",
    "panel":    "#1b1b2e",
    "text":     "#e0e0f0",
    "subtext":  "#8888aa",
}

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

def plot(df: pd.DataFrame):
    has_winrate = "win_rate_vs_greedy" in df.columns and df["win_rate_vs_greedy"].notna().any()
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

    # ---- 5. Win Rate (if available) ----
    if has_winrate:
        fig, ax = make_fig("Win Rate vs Greedy", PALETTE["winrate"])
        ax.set_ylabel("Win Rate", color=PALETTE["subtext"], fontsize=9)
        wr = df["win_rate_vs_greedy"].dropna()
        wr_iters = df.loc[wr.index, "iter"]
        ax.plot(wr_iters, wr, color=PALETTE["winrate"], alpha=0.4, linewidth=1)
        ax.plot(wr_iters, moving_avg(wr), color=PALETTE["winrate"], linewidth=2, label="Moving Average")
        ax.axhline(0.5, color=PALETTE["subtext"], linewidth=0.8, linestyle=":", label="50% baseline")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.legend(fontsize=8, labelcolor=PALETTE["subtext"], facecolor=PALETTE["panel"], edgecolor=PALETTE["grid"])
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        print(f"[ERROR] ファイルが見つかりません: {CSV_PATH}")
        sys.exit(1)

    df.columns = df.columns.str.strip()
    print(f"読み込み完了: {len(df)} 行  /  列: {list(df.columns)}")
    plot(df)