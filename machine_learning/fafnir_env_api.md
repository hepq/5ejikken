# fafnir_env.py 関数リファレンス

`machine_learning/fafnir_env.py` に定義されている関数・メソッドを、引数・戻り値・内容の
観点でまとめたもの。`server.py` のゲームルールを RL 用に抜き出した環境で、
外部から使うのは基本的に **`FafnirEnv` クラスの公開メソッド**（後述）のみでよい。
アンダースコア始まりの関数（`_make_bag` など）はモジュール内部のヘルパーで、
`FafnirEnv` の各メソッドから呼ばれる実装詳細であり、通常は外部から直接呼ばない。

## データ構造（dataclass）

| クラス      | フィールド | 内容 |
|-------------|-----------|------|
| `Player`    | `name: str`, `stones: List[str]`, `score: int` | 1プレイヤーの手札・スコア |
| `GameState` | `players: List[Player]`, `caretaker: int`, `bag: List[str]`, `trash: Dict[str,int]`, `trash_pile: List[str]`, `offer: List[str]`, `round: int`, `turn: int`, `phase: str`, `bid_win_counts: List[Dict[str,int]]`, `bid_lose_counts: List[Dict[str,int]]` | ゲーム全体の状態。`bid_win_counts`/`bid_lose_counts` はプレイヤー番号(0/1)ごとの「色別・勝敗別の累積入札枚数」で、ラウンドごとにリセットされる |

## 公開API: `FafnirEnv` クラス

外部コード（`train.py`, `agent.py`, `policy_wrapper.py` など）から呼ぶのはこのクラスのメソッドのみ。

| メソッド | 引数 | 戻り値 | 内容 |
|----------|------|--------|------|
| `__init__(score_to_win: int = SCORE_TO_WIN)` | `score_to_win`: このスコアに到達したプレイヤーが出た時点でゲーム終了（デフォルト40） | なし（インスタンス生成） | 環境を構築。`self.game` は `None`（`reset()` するまで未初期化） |
| `reset()` | なし | `Dict[str, Any]`（`get_obs(0)` と同じ形式。player0視点の観測） | 新しいゲームを開始する。caretaker をランダム決定、山札生成、初期手札配布、ラウンド開始ゴミ3枚seed、オファー設定を行う |
| `step(bids)` | `bids: List[List[str]]` — `[bid_p0, bid_p1]`。各プレイヤーが入札する色のリスト（同色重複可、`[]`は0枚入札） | `Tuple[obs_list, rewards, done, info]`（下記参照） | 両プレイヤーの入札を同時に受け取り、オークション解決 → ラウンド終了判定 → （終了していれば）次ラウンド準備、を1ターン分まとめて進める |
| `get_obs(player_index)` | `player_index: int`（0 または 1） | `Dict[str, Any]`（下記キー一覧） | 指定プレイヤー視点の観測辞書を返す。相手の手札は非公開（枚数のみ） |
| `get_state_vector(player_index)` | `player_index: int` | `List[float]`（47次元、下記内訳） | `get_obs()` の内容を固定長の数値ベクトルに変換する。NN（`FafnirNet`）の入力に使う |
| `render()` | なし | なし（標準出力に表示） | 現在のラウンド/ターン/caretaker、各プレイヤーの手札集計、オファー、ゴミ、残り山札数をデバッグ表示する |

### `step(bids)` の戻り値の詳細

- `obs_list: List[Dict[str, Any]]` — `[get_obs(0), get_obs(1)]`
- `rewards: List[int]` — `[reward_p0, reward_p1]`。通常ターンは `[0, 0]`、ラウンド終了ターンのみ
  そのラウンドの得点増分（`score_adds`）が入る
- `done: bool` — ゲーム終了フラグ（誰かが `score_to_win` に到達したら `True`）
- `info: Dict[str, Any]` — 以下のキーを持つ:
  - `winner: Optional[int]` — このターンのオークション勝者（両者0枚入札なら `None`）
  - `round: int`, `turn: int` — 現在のラウンド/ターン番号
  - `round_end: bool` — このターンでラウンドが終了したか
  - `game_winner: Optional[int]` — ゲーム終了時の勝者（`done=True` の時のみ意味を持つ）
  - `ranked: List[Tuple[str,int]]`（ラウンド終了時のみ） — 色ごとの手元合計枚数ランキング
  - `score_adds: List[int]`（ラウンド終了時のみ） — このラウンドで各プレイヤーが得たスコア増分
  - `scores: List[int]`（ラウンド終了時のみ） — ラウンド終了後の両者の累積スコア

### `get_obs(player_index)` の戻り値（キー一覧）

| キー | 型 | 内容 |
|------|-----|------|
| `my_hand` | `List[str]` | 自分の手札 |
| `my_score` | `int` | 自分の累積スコア |
| `opp_hand_count` | `int` | 相手の手札枚数（内容は非公開） |
| `opp_score` | `int` | 相手の累積スコア |
| `offer` | `List[str]` | 現在場に出ているオファー（入札禁止色） |
| `trash` | `Dict[str,int]` | 色ごとのゴミ累積枚数（今ラウンド中） |
| `trash_pile` | `List[str]` | ゴミに送られた石の実リスト（今ラウンド中） |
| `bag_left` | `int` | 山札の残り枚数 |
| `caretaker` | `int` | 現在のケアテーカーのプレイヤー番号 |
| `round` / `turn` | `int` | 現在のラウンド/ターン番号 |
| `phase` | `str` | `"BIDDING"` / `"GAME_END"` |
| `bid_win_counts` | `Dict[str,int]` | 自分が勝利した入札の色別累積枚数（今ラウンド中） |
| `bid_lose_counts` | `Dict[str,int]` | 自分が敗北した入札の色別累積枚数（今ラウンド中） |
| `opp_bid_win_counts` | `Dict[str,int]` | 相手が勝利した入札の色別累積枚数（今ラウンド中） |
| `opp_bid_lose_counts` | `Dict[str,int]` | 相手が敗北した入札の色別累積枚数（今ラウンド中） |

### `get_state_vector(player_index)` の47次元の内訳

| 区分 | 次元数 | 内容 |
|------|--------|------|
| 自分の手元（色ごと枚数） | 6 | GOLD + 5色 |
| 相手の手元（合計枚数のみ） | 1 | |
| 捨て場（色ごと枚数） | 6 | |
| 現在のオファー（ワンホット） | 6 | 出現色を1 |
| 自分のスコア | 1 | |
| 相手のスコア | 1 | |
| ラウンド数 | 1 | |
| ケアテーカーが自分か | 1 | |
| （小計） | 23 | |
| 自分が勝利した入札（色ごと合計） | 6 | |
| 自分が敗北した入札（色ごと合計） | 6 | |
| 相手が勝利した入札（色ごと合計） | 6 | |
| 相手が敗北した入札（色ごと合計） | 6 | |
| （小計） | 24 | |
| **合計** | **47** | |

## 内部ヘルパー関数（モジュールレベル、`_`始まり）

`GameState` を直接引数に取り、破壊的に変更する（戻り値がある場合も副作用が主）。
`FafnirEnv` の実装詳細であり、通常は外部から呼ぶ必要はない。

### 山札・配布

| 関数 | 引数 | 戻り値 | 内容 |
|------|------|--------|------|
| `_make_bag()` | なし | `List[str]` | `STONE_COUNT` に従って全色の石を積んだ山札を作りシャッフルして返す |
| `_init_trash()` | なし | `Dict[str,int]` | 全色0のゴミカウント辞書を作る |
| `_draw_one(bag)` | `bag: List[str]` | `Optional[str]` | 山札から1個引く（`pop()`）。空なら `None` |
| `_seed_trash(game, n=3)` | `game`, `n: int` | `List[str]`（引いた石のリスト） | ラウンド開始時、山札から `n` 枚引いてゴミに追加する |
| `_deal_initial_hands(game)` | `game` | なし | 全員の手札をクリアし、caretaker に11枚・他10枚を配る |
| `_setup_offer(game)` | `game` | `bool`（オファーが作れたか） | 2色以上出るまで山札から2枚ずつ引き続け、場（offer）を作る |

### ゴミ・ラウンド終了判定

| 関数 | 引数 | 戻り値 | 内容 |
|------|------|--------|------|
| `_is_trash_limit_reached(game)` | `game` | `bool` | いずれかの色のゴミが `TRASH_LIMIT`（6）以上か |
| `_trash_trigger_color(game)` | `game` | `Optional[str]` | 上限に達した色（最初に見つかったもの）。なければ `None` |
| `_should_force_round_end_by_bag(game)` | `game` | `bool` | 山札残りが2枚未満か（強制ラウンド終了条件） |
| `_line_up_trash(game, stones)` | `game`, `stones: List[str]` | なし | 指定した石をまとめてゴミに送る（`trash`カウントと`trash_pile`両方を更新） |

### スコアリング

| 関数 | 引数 | 戻り値 | 内容 |
|------|------|--------|------|
| `_rank_colors(game)` | `game` | `List[Tuple[str,int]]` | 両者の手元合計枚数で色をランキング（同数はCOLORSの先頭＝赤が上位） |
| `_compute_player_score(game, player)` | `game`, `player: Player` | `int` | 1位色×3点、2位色×2点、その他×-1点（`PENALTY_THRESHOLD`=5枚以上はその色0点）、金は常に+1点、としてそのプレイヤーのラウンド加算点を計算する |
| `_apply_round_scoring(game)` | `game` | `Tuple[ranked, adds]` | 全プレイヤーに `_compute_player_score` を適用し、`player.score` に加算（0未満にはならない）。ランキングと各人の加算点を返す |

### ラウンドリセット

| 関数 | 引数 | 戻り値 | 内容 |
|------|------|--------|------|
| `_reset_for_new_round(game)` | `game` | なし | 山札・ゴミ・オファーを再生成し、手札を配り直し、ラウンド開始ゴミをseedし、`bid_win_counts`/`bid_lose_counts` をゼロクリアする。caretaker は0にリセット |

### オークション解決

| 関数 | 引数 | 戻り値 | 内容 |
|------|------|--------|------|
| `_resolve_auction(game, bids)` | `game`, `bids: List[List[str]]`（`[bid_p0, bid_p1]`） | `Optional[int]`（勝者インデックス。両者0枚なら `None`） | 入札数が多い方を勝者とする（同数ならcaretakerが負け側でタイブレーク）。両者0枚ならオファーをゴミへ送り両者-1点。勝者は入札した石を手札から取り除いてゴミに送り、オファーを獲得＋1点、`bid_win_counts`/`bid_lose_counts` を更新し、caretakerを勝者に更新する |

## 主な定数

| 定数 | 値 | 内容 |
|------|-----|------|
| `COLORS` | `["red","orange","yellow","green","blue"]` | タイブレーク順（先頭が強い） |
| `GOLD` | `"gold"` | 金の色名 |
| `STONE_COUNT` | 金20・各色12 | 山札の初期内訳 |
| `TRASH_LIMIT` | 6 | この枚数に達した色があるとラウンド強制終了 |
| `SEED_TRASH_AT_ROUND_START` | 3 | ラウンド開始時に山札からゴミへseedする枚数 |
| `POINT_CHIP` | 1 | オークション勝利時の即時加点 |
| `SCORE_TO_WIN` | 40 | ゲーム終了スコア（`server.py` の1000とは異なる、要注意） |
| `PENALTY_THRESHOLD` | 5 | 同色をこれ以上持つとその色のラウンド加点が0点になる枚数 |

## 使用例

```python
from fafnir_env import FafnirEnv

env = FafnirEnv()
obs0 = env.reset()                      # ゲーム開始、player0視点のobsを取得
sv0 = env.get_state_vector(0)           # NN入力用47次元ベクトル

bids = [["red", "red"], []]             # [P0の入札, P1の入札]
obs_list, rewards, done, info = env.step(bids)

env.render()                            # デバッグ用の盤面表示
```

`if __name__ == "__main__":` ブロック内にはこの環境専用の簡易貪欲法ボット `greedy_bid()` が
定義されているが、これは `python fafnir_env.py` で直接実行した場合の自己対戦デモ専用であり、
`import fafnir_env` した際には参照できない（モジュールのAPIには含まれない）。
