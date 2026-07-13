# Fafnir DQN プログラム解説

`project/dqn/` は、ファフニル（2人対戦・宝石入札ゲーム）のAIを **DQN (Deep Q-Network)** で学習する最小構成の強化学習パイプラインです。既存のPPO実装（`project/machine_learning/`）と同じ環境・状態表現・報酬設計を共有しており、学習アルゴリズム部分だけをDQNに置き換えています。

## 1. DQNとは

DQNは「状態 s で行動 a を取ったときの将来の割引報酬和（行動価値 Q(s, a)）」をニューラルネットワークで近似する価値ベースの強化学習手法です。方策を直接学習するPPOと異なり、Q値さえ正確なら「Q値が最大の行動を選ぶ」だけで最適方策が得られます。

学習は次のベルマン方程式に基づくTD学習で行います。

```
y = r + γ · (1 - done) · max_a' Q_target(s', a')     ← TDターゲット
L = SmoothL1( Q(s, a), y )                            ← 損失
```

素朴なQ学習をニューラルネットに乗せると発散しやすいため、DQNでは次の2つの安定化装置を使います（本実装もこの2つのみを持つ最小構成です）。

| 装置 | 役割 | 本実装での場所 |
|---|---|---|
| 経験再生 (Experience Replay) | 遷移をバッファに貯めてランダムサンプリングし、時系列相関を除去する | `dqn_agent.py` の `ReplayBuffer` |
| ターゲットネットワーク | TDターゲット計算専用の固定ネットワークを持ち、一定ステップごとに同期する | `dqn_agent.py` の `target_q` / `sync_target()` |

探索は **ε-greedy**（確率εでランダムな合法行動、それ以外はQ値最大の行動）で行い、εは学習の進行に応じて線形に減衰させます。

## 2. ファイル構成

```
project/dqn/
├── dqn_network.py        # Q-Network（分岐型）の定義 + ε-greedy行動選択
├── dqn_agent.py          # ReplayBuffer + DQNAgent（TD学習ステップ）
├── train_dqn.py          # 自己対戦トレーニングループ（エントリーポイント）
├── policy_wrapper_dqn.py # 学習済みモデルを実サーバー用ボットに接続する橋渡し
├── ai_bot_dqn.py         # DQNモデルで対戦するSocket.IOボット
├── EXPLANATION.md        # このファイル（プログラム解説）
└── USAGE.md              # 利用方法
```

既存コードとの対応関係（PPO実装のどれに相当するか）:

| DQN版 | PPO版 (`machine_learning/`) | 共有しているもの |
|---|---|---|
| `dqn_network.py` | `network.py` | 状態次元(47)・色ごとマルチヘッド行動空間・合法手マスキングの設計 |
| `dqn_agent.py` | `agent.py` | — （アルゴリズムはPPO→DQNに置き換え） |
| `train_dqn.py` | `train.py` | `FafnirEnv`・報酬設計・評価相手 `apex_bid`・`TRAIN_SCORE_TO_WIN` を **import して再利用** |
| `policy_wrapper_dqn.py` | `policy_wrapper.py` | `_encode_state()`（47次元エンコード）と `_observe_last_result()`（入札履歴追跡）を **継承・importで再利用** |
| `ai_bot_dqn.py` | `ai_bot.py` | クライアントの構造（brain_loop / debounce / sanitize_bid）はそのまま |

ゲーム環境は `machine_learning/fafnir_env.py` の `FafnirEnv` をそのまま import して使用します（ルールの再実装はしていません）。

## 3. 状態・行動・報酬の設計

### 状態（入力）: 47次元ベクトル

`fafnir_env.get_state_vector()` の出力をそのまま使います。内訳は
自分の手札の色別枚数(6) + 相手の手札合計(1) + 捨て場の色別枚数(6) + オファーのワンホット(6) + スコア・ラウンド・ケアテーカー(4) + 今ラウンドの入札履歴（勝敗×自他×色別、24）= 47次元です。

### 行動空間: 分岐型Q-Network (Branching DQN)

1ターンの入札は「6色（金+5色）それぞれ何枚出すか（各0〜5枚）」なので、そのまま列挙すると 6^6 = 46,656 通りの出力が必要になり、素朴なDQNでは扱えません。

そこでPPO版 `network.py` のマルチヘッド方策と同じ発想で、**色ごとに独立したQ値ヘッド**を持たせ、全体の行動価値を各ヘッドの和として定義します。

```
Q(s, a) = Σ_c Q_c(s, a_c)        （c = gold, red, ..., blue）
```

和の形なので「Q(s,a) を最大化する行動」は**各色ヘッドで独立に argmax を取るだけ**で求まり、行動選択もTDターゲットの max 計算も O(色数 × 枚数クラス) で済みます。ネットワーク構造は次の通りです。

```
入力 47次元
  → Linear(47,128) → ReLU → Linear(128,128) → ReLU   （共有エンコーダ）
  → 色ごとに Linear(128, 6)  × 6ヘッド                （各色の0〜5枚のQ値）
出力: (6色, 6枚数クラス) のQ値テーブル
```

### 合法手マスキング

PPO版と同じルールをQ値マスクで強制します。

- オファーに含まれる色（禁止色）は 0枚のみ選択可能
- 手持ち枚数を超える枚数は選択不可（Q値を -inf にする）

0枚入札は常に合法なので、マスク後も必ず行動が存在します。マスクは行動選択時（`QNet.act()`）と、TDターゲットの `max_a' Q_target(s',a')` 計算時（`batch_legal_mask()`）の両方に適用します。

### 報酬（`train.py` と同一の設計）

- 通常ターン: 0
- ラウンド終了時: `P0の獲得点 − P1の獲得点`（相対報酬）
- ゲーム終了時: 勝利 `+WIN_BONUS` / 敗北 `−WIN_BONUS`（デフォルト10.0）

また、ラウンド終了で手札・オファーがリセットされるため、`done=1` はラウンド終了時に立て、**ブートストラップをラウンド単位で打ち切ります**（PPO版がGAEをround_endで打ち切るのと同じ考え方）。

### 自己対戦

P0・P1 の両方が同じQ-Networkでε-greedy行動し、**P0の遷移のみ**をReplayBufferに積みます（PPO版 `collect_rollout()` と同じ方針）。学習用ゲームは `TRAIN_SCORE_TO_WIN=40` 点先取（`train.py` から import）で短く区切り、評価は本番と同じ1000点先取で行います。

## 4. 学習ループ（`train_dqn.py`）の流れ

1ステップごとに以下を繰り返します。

```
1. 両プレイヤーが ε-greedy で入札を選択（同じQ-Network = 自己対戦）
2. env.step() で1ターン進め、報酬を計算
3. P0 の遷移 (s, a, r, s', done, s'の合法手情報) を ReplayBuffer へ
4. learn_start ステップ以降、ミニバッチを1回サンプリングして勾配更新
5. target_update ステップごとにターゲットネットワークを同期
6. eval_interval ごとに Apex EV Maximizer（train.py のルールベースbot）と
   1000点先取で対戦し、平均得点差を記録
7. log_interval ごとに CSV へ1行追記 / save_interval ごとにチェックポイント保存
```

損失にはHuber損失（SmoothL1）を使い、勾配ノルムをクリップしています。ラウンド終了時の報酬（相対得点+勝利ボーナス）はスケールが大きいため、二乗誤差より発散しにくくなります。

## 5. 学習済みモデルの実サーバー接続

`policy_wrapper_dqn.DQNPolicy` が、実サーバーの `state_update` 辞書（`last_state`）から47次元ベクトルを再構成し（`policy_wrapper._encode_state()` を再利用）、`QNet.act()` のgreedy選択（ε=0）で入札リストを返します。入札履歴のカウンタは `ModelPolicy._observe_last_result()` を継承して再利用しています。

`ai_bot_dqn.py` はこの `DQNPolicy` を `choose_bid()` に差し込んだSocket.IOクライアントで、`machine_learning/ai_bot.py` と同じ動作（BIDDINGで自分の番なら入札、RESULT/ROUND_ENDで自動OK）をします。

## 6. ログとチェックポイント

- `dqn_train_log.csv`: `step, elapsed_sec, loss, epsilon, mean_reward, eval_margin_vs_apex`
  （`eval_margin_vs_apex` は評価を行ったステップのみ値が入る）
- `checkpoints/dqn_step{step:07d}.pt`: `QNet` の `state_dict`。`--resume` で学習再開、`DQNPolicy` / `ai_bot_dqn.py --model` で対戦利用が可能。

## 7. PPO版との違い（まとめ）

| 項目 | PPO版 (`machine_learning/`) | DQN版 (`dqn/`) |
|---|---|---|
| 学習対象 | 方策 π(a\|s) + 状態価値 V(s) | 行動価値 Q(s, a) |
| データの使い方 | on-policy（収集→更新→破棄） | off-policy（ReplayBufferから再利用） |
| 探索 | 方策のサンプリング + エントロピーボーナス | ε-greedy（線形減衰） |
| 安定化 | クリップ付き方策比・GAE | ターゲットネットワーク・経験再生・Huber損失 |
| 更新単位 | 512ステップのロールアウトごと | 1環境ステップごとにミニバッチ1回 |
| 環境・状態・報酬・評価 | 共通（`fafnir_env.py` / 47次元 / 相対報酬+勝利ボーナス / vs Apex） | 同左（import で共有） |
