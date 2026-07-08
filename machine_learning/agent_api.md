# agent.py 関数リファレンス

`machine_learning/agent.py` に定義されている関数・メソッドを、引数・戻り値・内容の
観点でまとめたもの。PPO (Proximal Policy Optimization) による自己対戦学習用の
エージェント実装で、`train.py` から `PPOAgent` クラスを介して使う。

## データ構造（dataclass）

| クラス | フィールド | 内容 |
|--------|-----------|------|
| `Transition` | `state: List[float]`（状態ベクトル）, `action: List[int]`（色ごとの入札枚数、6次元）, `log_prob: float`（行動時の `log π_old(a\|s)`）, `reward: float`, `value: float`（`V(s)` 推定値）, `done: bool`（エピソード終了フラグ）, `hand_counts: List[int]`（色ごとの手持ち枚数）, `offer_mask: List[int]`（禁止色なら1） | 1ステップ分の遷移データ。`reward`/`done` は `select_action()` の呼び出し元が後から埋める |

## `ReplayBuffer` クラス

1回の rollout 分の `Transition` を蓄積するバッファ。PPO はオンポリシーなので `update()` 後は `clear()` される。

| メソッド | 引数 | 戻り値 | 内容 |
|----------|------|--------|------|
| `__init__()` | なし | なし（インスタンス生成） | `self.transitions = []` で空リストを初期化 |
| `push(t)` | `t: Transition` | なし | バッファ末尾に遷移データを1件追加する |
| `clear()` | なし | なし | バッファを空リストにリセットする |
| `__len__()` | なし | `int` | 現在バッファに入っている遷移数（`len(buffer)` で呼べる） |
| `compute_returns_and_advantages(last_value, gamma=0.99, lam=0.95)` | `last_value: float`（バッファ末尾状態の `V(s)`。エピソード途中で打ち切った場合のブートストラップ用、エピソード終端なら0.0でよい）, `gamma: float`（割引率）, `lam: float`（GAEのλ） | `Tuple[List[float], List[float]]` — `(returns, advantages)` | GAE (Generalized Advantage Estimation) で各ステップの Advantage `A_t` と Return `R_t = A_t + V(s_t)` を、時刻を逆順（末尾→先頭）に走査して計算する。`done=True` のステップでは次状態の価値を0扱いにする（`mask=0.0`） |
| `make_tensors(returns, advantages)` | `returns: List[float]`, `advantages: List[float]`（`compute_returns_and_advantages()` の戻り値） | `Dict[str, torch.Tensor]`（キー: `states`, `actions`, `old_log_prob`, `returns`, `advantages`, `hand_counts`, `offer_masks`） | バッファ内の全遷移をバッチ用テンソルに変換する。`advantages` はここで平均0・標準偏差1に正規化される（学習安定化のため） |

## `PPOAgent` クラス

ファフニル用 PPO エージェント本体。ネットワーク（`FafnirNet`）・オプティマイザ（Adam）・`ReplayBuffer` を内包する。

| メソッド | 引数 | 戻り値 | 内容 |
|----------|------|--------|------|
| `__init__(gamma=0.99, lam=0.95, clip_eps=0.2, lr=3e-4, epochs=4, batch_size=64, c1=0.5, c2=0.01, device="cpu")` | `gamma`: 割引率 / `lam`: GAEのλ / `clip_eps`: PPOクリップ幅 / `lr`: Adamの学習率 / `epochs`: 1バッファあたりの更新（epoch）回数 / `batch_size`: ミニバッチサイズ / `c1`: value_loss の重み係数 / `c2`: entropy_bonus の重み係数 / `device`: 実行デバイス文字列（`"cpu"`/`"cuda"`など） | なし（インスタンス生成） | ハイパーパラメータを保存し、`FafnirNet` インスタンス・Adamオプティマイザ・空の `ReplayBuffer` を構築する |
| `select_action(obs, state_vec)` | `obs: Dict[str, Any]`（`FafnirEnv.get_obs()` 形式の観測。`my_hand`/`offer` を参照）, `state_vec: List[float]`（`get_state_vector()` で得た状態ベクトル） | `Tuple[List[str], Transition]` — `(bid, transition)` | `self.net.act()` を呼んで現在方策から入札（色のリスト、例 `["red","blue"]`）を確率的にサンプリングし、`log_prob`・`value` を得る。手札・オファーから `hand_counts`/`offer_mask` を算出し、`reward`/`done` 未設定の `Transition` を組み立てて返す（`reward`/`done` は呼び出し元が後で設定してから `buffer.push()` する想定） |
| `update(last_value=0.0)` | `last_value: float`（バッファ末尾状態の `V(s)`。エピソード途中で打ち切った場合のブートストラップ用、エピソード終端なら0.0） | `Dict[str, float]`（キー: `policy_loss`, `value_loss`, `entropy` の平均値。バッファが空、または全ミニバッチがサイズ2未満でスキップされた場合は空辞書 `{}`） | `ReplayBuffer` のデータを使って PPO-Clip による方策更新を行う。手順: ① `compute_returns_and_advantages()` で Advantage/Return を計算 → ② `make_tensors()` でテンソル化 → ③ `epochs` 回、ミニバッチにシャッフル分割して: `self.net.evaluate()` で新方策の `log_prob`/`value`/`entropy` を再計算 → 新旧方策比 `ratio = exp(new_log_prob - old_log_prob)` を `[1-clip_eps, 1+clip_eps]` にクリップして `policy_loss` を計算 → `value_loss`（MSE）と `entropy` を合わせて `loss = policy_loss + c1*value_loss - c2*entropy` を逆伝播 → 勾配クリッピング（`max_norm=0.5`）してオプティマイザを1ステップ進める。更新後は `buffer.clear()` し、`net.eval()` に戻す（サイズ2未満のミニバッチは BatchNorm の制約でスキップされる） |
| `save(path)` | `path: str` | なし | `self.net.save(path)` を呼び、ネットワークの重みをファイルに保存する（`FafnirNet.save()` の薄いラッパー） |
| `load(path)` | `path: str` | なし | `self.net.load(path)` を呼び、ファイルからネットワークの重みを読み込む（`FafnirNet.load()` の薄いラッパー） |

## 主な依存・関連ファイル

- `network.py` の `FafnirNet`（本体のニューラルネット。`act()`＝行動選択、`evaluate()`＝再評価に使用）、
  `ALL_COLORS`/`NUM_COLORS`/`NUM_BID_CLASSES`/`STATE_DIM` を import して使う。
- `fafnir_env.py` の `FafnirEnv` は `agent.py` からは import されないが、`if __name__ == "__main__":`
  の動作確認ブロック内でのみ使われる（`select_action()` → `env.step()` → `buffer.push()` → `update()`
  という一連の流れの実例）。

## 使用例

```python
from agent import PPOAgent
from fafnir_env import FafnirEnv

env = FafnirEnv()
agent = PPOAgent()

obs = env.reset()
state_vec = env.get_state_vector(0)

bid, transition = agent.select_action(obs, state_vec)
# ... env.step() 等で reward / done を得る ...
transition.reward = reward
transition.done = done
agent.buffer.push(transition)

# 一定ステップ溜まったら更新
stats = agent.update(last_value=0.0)
print(stats)  # {"policy_loss": ..., "value_loss": ..., "entropy": ...}

agent.save("checkpoints/model.pt")
```
