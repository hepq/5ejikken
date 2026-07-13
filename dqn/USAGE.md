# Fafnir DQN 利用方法

プログラムの設計・仕組みの解説は [EXPLANATION.md](EXPLANATION.md) を参照してください。

## 1. 前提

- リポジトリ同梱の `project/venv/`（Windows用）に `torch` がインストールされていること
  （PPOパイプラインと同じ依存。未インストールなら `pip install torch`）
- 学習・スモークテストはサーバー不要（`machine_learning/fafnir_env.py` をインプロセスで使用）
- **すべてのスクリプトは `project/dqn/` を作業ディレクトリとして実行する**
  （チェックポイント・ログのデフォルトパスが相対パスのため）

```powershell
cd project\dqn
..\venv\Scripts\Activate.ps1   # または ..\venv\Scripts\python.exe を直接使う
```

## 2. 動作確認（スモークテスト）

各モジュールは単体で実行すると自己テストが走ります。

```powershell
python dqn_network.py   # Q-Networkのforward + act() テスト
python dqn_agent.py     # 遷移収集200step + 学習ステップ5回のテスト
```

## 3. 学習の実行

```powershell
# デフォルト設定（200,000ステップ）で学習
python train_dqn.py

# 短時間で試す場合
python train_dqn.py --total-steps 20000 --eval-interval 5000 --save-interval 10000
```

学習中の出力例:

```
[step     500/200000]      1.2s  eps=0.991  reward=+0.530  loss=2.0986
  ★ 評価 [step 10000]  vs Apex EV Maximizer（1000点先取×20戦）  平均得点差(自分-相手): -12.3
```

成果物:

- `checkpoints/dqn_step{ステップ数:07d}.pt` — モデルのチェックポイント
- `dqn_train_log.csv` — 学習ログ（列: `step, elapsed_sec, loss, epsilon, mean_reward, eval_margin_vs_apex`）

### チェックポイントから再開

```powershell
python train_dqn.py --resume checkpoints/dqn_step0100000.pt
```

（ネットワークの重みのみ復元されます。optimizer状態・ReplayBuffer・εは初期値から）

### 主なコマンドライン引数

`python train_dqn.py --help` で全一覧を確認できます。

| 引数 | デフォルト | 説明 |
|---|---|---|
| `--total-steps` | 200000 | 総環境ステップ数 |
| `--learn-start` | 1000 | 学習を開始するまでの遷移蓄積数 |
| `--gamma` | 0.99 | 割引率 |
| `--lr` | 1e-4 | Adam学習率 |
| `--batch-size` | 64 | ミニバッチサイズ |
| `--buffer-size` | 50000 | 経験再生バッファ容量 |
| `--target-update` | 1000 | ターゲットネットワーク同期間隔（ステップ） |
| `--eps-start` / `--eps-end` | 1.0 / 0.05 | ε-greedyの初期値・最終値 |
| `--eps-decay-steps` | 50000 | εを線形減衰させるステップ数 |
| `--win-bonus` | 10.0 | ゲーム勝利/敗北のボーナス報酬 |
| `--eval-interval` | 10000 | 評価間隔（ステップ） |
| `--eval-games` | 20 | 評価時の対戦ゲーム数（1000点先取） |
| `--save-interval` | 20000 | チェックポイント保存間隔（ステップ） |
| `--log-interval` | 500 | CSVログ書き出し間隔（ステップ） |
| `--checkpoint-dir` | `checkpoints` | チェックポイント保存先 |
| `--log-path` | `dqn_train_log.csv` | ログCSVのパス |
| `--resume` | （なし） | 再開するチェックポイントのパス |

## 4. 学習済みモデルで実サーバーと対戦する

サーバーを起動（`project/` で実行）:

```powershell
uvicorn server:socket_app --host 0.0.0.0 --port 8765 --reload
```

DQNボットを接続（`project/dqn/` で実行）:

```powershell
python ai_bot_dqn.py --url http://127.0.0.1:8765 --room room1 --name DQN --model checkpoints/dqn_step0200000.pt
```

対戦相手は人間CLI（`python clients/human_cli.py ...`）や他のボット、観戦は `python clients/spectator_gui.py ...` が使えます（いずれも `project/` で実行）。

### 自作クライアントへの組み込み

```python
from policy_wrapper_dqn import DQNPolicy

_policy = DQNPolicy("checkpoints/dqn_step0200000.pt")  # epsilon=0.0（greedy）

def choose_bid(hand):
    return _policy.choose_bid(hand, last_state, my_index)
```

`last_state` はサーバーの `state_update` イベントで受け取る状態辞書、`my_index` は `player_assigned` で受け取る自分のプレイヤー番号です（`ai_bot_dqn.py` が実装例）。

## 5. トラブルシューティング

- **`ModuleNotFoundError: fafnir_env` など**
  → 各スクリプトはファイル自身の位置から `../machine_learning` を `sys.path` に追加するため、リポジトリのディレクトリ構成（`project/dqn/` と `project/machine_learning/` が並ぶ形）を崩さないでください。
- **`ModuleNotFoundError: torch`**
  → `pip install torch`（`requirements.txt` には含まれていません）。
- **コンソールの日本語が文字化けする**
  → cp932コンソールの表示上の問題で、学習自体には影響しません。気になる場合は `$env:PYTHONIOENCODING = "utf-8"` を設定するか、UTF-8対応ターミナルを使用してください。
- **評価（★評価）に時間がかかる**
  → 評価は本番と同じ1000点先取のため1ゲームが長めです。`--eval-games` を減らすか `--eval-interval` を広げてください。
