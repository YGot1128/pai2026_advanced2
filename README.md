# 能動的な注視 × ACT × ALOHA シミュレーション

Physical AI 応用2講座 最終課題のリポジトリです。応用1講座の最終課題を「第1回」、このリポジトリ（応用2講座）を「第2回」と呼びます。

> 第1回のリポジトリ（<https://github.com/YGot1128/pai2026_advanced1>）から派生しました。第1回で ACT をスクラッチ実装し、
> ALOHA シミュレータの transfer cube で成功率を測りました。このリポジトリでは、その ACT・学習ループ・評価をそのまま使います。

結果の要約は[結果](#結果)、事前検証は [docs/FEASIBILITY.md](docs/FEASIBILITY.md)（transfer cube）と [docs/FEASIBILITY_INSERTION.md](docs/FEASIBILITY_INSERTION.md)（insertion）、評価の出力の読み方は [docs/EVALUATION.md](docs/EVALUATION.md) にあります。

---

## 概要

手首カメラなしで細かい作業をするために、ロボットの「眼」を作業対象へ向ける **EyeRobot 2.0**（arXiv 2610.03710）の考え方を、
ALOHA 双腕ロボットのシミュレータで簡略化して再現し、第1回の ACT（固定の上方カメラ・関節角の行動）と比べます。

| 項目 | 内容 |
|---|---|
| タスク | **transfer cube**: 右腕でキューブを掴み、左腕に受け渡す<br>**insertion**: 右腕のペグを、左腕のソケットに差し込む |
| 手法 | ACT（第1回のスクラッチ実装）に、**注視カメラ**と**注視点を基準にした行動表現**を加える |
| 注視カメラ | 固定した眼の位置 (0, 0, 0.6) から、注視点（キューブ。insertion ではペグとソケットの中点）へ look-at で向けたカメラ。中心窩の代わりに画角 78°・20° の 2 枚を描画する |
| 行動 | 両腕の手先の姿勢を、眼を注視点へ向けた座標系で表す。実行時に自作の IK で目標関節角に戻す |
| データ | [`lerobot/aloha_sim_transfer_cube_human`](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human)と [`lerobot/aloha_sim_insertion_human`](https://huggingface.co/datasets/lerobot/aloha_sim_insertion_human)（人間のデモ各 50 本）。デモをシミュレータで再生しながら注視カメラで描画し直し、**新しいデモを集めずに**学習データを作る |
| シミュレータ | [gym-aloha](https://github.com/huggingface/gym-aloha)（MuJoCo / dm_control） |
| 評価指標 | シミュレータ上でのタスク成功率 |

### 第2回の講義との対応

| 講義 | このリポジトリで使うところ |
|---|---|
| 空間の記述と変換 | look-at で注視の回転を作る、ワールド ⇄ 注視座標の変換、手先の姿勢の 6D 表現 |
| 運動学 | ALOHA の腕（ViperX 300、6 自由度）の順運動学・ヤコビアン・逆運動学（減衰最小二乗法）、手首の特異点 |
| 動力学・ロボット制御 | 今回は扱っていない（首（pan-tilt）を足し、PD・重力補償・計算トルク制御で注視点を追わせる案は未実施） |

### 比べるもの

- **行動の表し方**（transfer cube）: 関節角（第1回）/ ワールド座標の手先 / 注視座標の手先（原点が眼の A と、原点が注視点の B）
- **カメラ構成**（transfer cube・insertion）: 固定の top（第1回）/ 画素数を揃えた top（224×224。transfer cube だけ）/ 向きを固定した 78°＋20° / 注視カメラ（78°＋20°）
- **評価の配置**: 学習デモと同じ配置 / 学習に使っていない配置（範囲は学習デモと同じ）

事前検証（[docs/FEASIBILITY.md](docs/FEASIBILITY.md)）では、transfer cube でも視線は 1 エピソードで中央値 23.5° 動きました。
固定の top は真上から全体が見えるので、注視カメラとの違いは「見えるかどうか」ではなく、解像度（同じ画素数でキューブに約 20 倍の画素）と行動の座標系に出ると考えています。
そのため、画素数を揃えた top と固定の狭い画角を対照に入れています。

## 結果

成功率は、学習シード 3 本の合計です。「学習内」は学習デモと同じ配置（評価シード 0〜49）、「学習外」は学習に使っていない配置（シード 50〜199）を指します。

**transfer cube**

| 変えたもの | カメラ | 行動 | 学習内（150 回） | 学習外（450 回） |
|---|---|---|---|---|
| 基準（第1回） | top 480×640 | 関節角 | 77.3% | **81.1%** |
| 行動の表し方 | top 480×640 | ワールド座標の手先 | 74.7% | 74.7% |
| | top 480×640 | 注視座標の手先 A（原点が眼） | 70.7% | 70.0% |
| | top 480×640 | 注視座標の手先 B（原点が注視点） | 72.7% | 68.0% |
| カメラ | top 224×224 | 関節角 | 81.3% | 70.0% |
| | 固定 78°＋20° | 関節角 | 74.7% | 65.3% |
| | 注視 78°＋20° | 関節角 | 81.3% | 72.4% |

**insertion**（行動は関節角。学習内は、検証に回したデモの配置を除く）

| カメラ | 学習内（135 回） | 学習外（450 回） |
|---|---|---|
| 固定 78°＋20° | 35.6% | **28.2%** |
| 注視 78°＋20° | 35.6% | 18.2% |

- **行動の表し方**: 注視座標 B で表すと、キューブを掴む瞬間の右手先の位置のばらつきは 8.18 cm から 1.55 cm に縮みました。しかし、学習外の成功率は関節角を下回りました（68.0% 対 81.1%、Fisher の正確検定で p < 0.0001）。
- **注視カメラ**: 向きを固定したカメラと比べると、視線が大きく動く transfer cube では 7.0 pt 高く（p = 0.001）、ほとんど動かない insertion では 7.3 pt 低くなりました（p = 0.002）。どちらもシード 0〜199 × 学習シード 3 本の全 600 回の比較（McNemar の正確検定）で、学習シード 3 本とも同じ向きです。ただし、transfer cube でも、画素数を揃えた top との差は見られませんでした（+1.8 pt、p = 0.42）。
- **自作の運動学**: 順運動学とヤコビアンは MuJoCo の値と一致しました。デモ 50 本の行動を手先の姿勢に直し、逆運動学で関節角に戻して再生すると、許容誤差を厳しくした場合に 49 本、評価で使った許容誤差で 47 本が成功しました。
- **限界**: 注視点は学習しておらず、シミュレータの物体の位置（真値）を使っています。視線の向きと距離も、ポリシーには入力していません。

## スクラッチ実装と借用部分の線引き

第1回と同じく、**学習・推論の中身に関わる部分はすべて自前で実装**します。

| 自前で実装する | 借用する |
|---|---|
| ACT 一式（Multi-Head Attention・位置エンコーディング・CVAE・action chunking / temporal ensembling。第1回） | 物理シミュレータと描画（gym-aloha / MuJoCo） |
| 比較用の Diffusion / Flow Matching ヘッド（第1回） | データセットのダウンロードと読み出し |
| 順運動学・ヤコビアン・逆運動学（第2回） | ResNet18 の ImageNet 事前学習重み |
| look-at、ワールド ⇄ 注視座標の変換、6D 回転表現（第2回） | 学習ループの定型処理（PyTorch Lightning。`exps/train.py` の中だけ） |
| 注視カメラによるデモの再描画、評価ハーネス | |

- MuJoCo の運動学の計算（`mj_jacBody` など）は、自前の実装の答え合わせ（テスト）にだけ使い、`src/` では使いません。
- EyeRobot 2.0 のコードは 2026-11 時点で公開されていません。公開されても、構成や設定値を参照するだけで、コードは写しません。

## 生成 AI（Claude Code）の使い方と分担

この課題は、講義の内容（座標変換・運動学）と模倣学習を自分で学ぶことも目的にしているため、**手法の中核は自分で実装する**と決めて分担しています。
分担の約束は Claude Code への指示書（CLAUDE.md、非公開）に書き、全セッションで守らせています。Claude が関わったコミットには `Co-Authored-By: Claude` が付きます。

| 担当 | 内容 |
|---|---|
| 自分 | 第1回: Multi-Head Attention、位置エンコーディング、Transformer の層、観測トークン列、ACT 本体と CVAE の損失、Diffusion / Flow Matching のデノイザ・損失・サンプラー<br>第2回: 回転と同次変換、順運動学・ヤコビアン・逆運動学、look-at、ワールド ⇄ 注視座標の変換、回転の 6D 表現、2 枚の画像を ACT に入れる部分 |
| Claude Code | 上のファイルの骨組み（docstring・テンソル形状のコメント・手順のコメント）と単体テスト、学習・評価・デモ再描画の配線（`exps/`・`scripts/`）、事前検証、ドキュメントの下書き |

進め方: 実装の前に考え方・数式・数値例の解説を受ける → 自分で実装してテストを通す（Claude は中身を書かない）→ 理解チェックに自分の言葉で答え、添削を受ける → レビューを受ける。

## リポジトリ構成

```
.
├── .devcontainer/             # 開発環境（Ubuntu 24.04 + uv + MuJoCo の EGL 描画）
├── .githooks/pre-commit       # コミット時に、ステージした .py に ruff と ty をかける
├── src/pai_act/               # ★ は python -m で直接実行できるモジュール
│   ├── data/
│   │   ├── dataset.py         # LeRobot v3.0 形式データセットの読み出し【借用: ファイルI/O】
│   │   ├── chunk_dataset.py   # 学習サンプルの切り出し（観測1フレーム + 行動kステップ）
│   │   ├── normalize.py       # 統計量の算出と正規化
│   │   └── check_dataset.py   # ★ データセットの中身と整合性の確認
│   ├── nn/                    # タスクに依存しない部品
│   │   ├── attention.py       # Multi-Head Attention
│   │   ├── transformer.py     # Encoder / Decoder 層
│   │   ├── position.py        # sinusoidal 位置エンコーディング（1D / 2D）
│   │   └── backbone.py        # ResNet18【借用: 事前学習重み】
│   ├── policies/              # 比較実験の対象
│   │   ├── base.py            # 共通インタフェース（compute_loss / predict_chunk）
│   │   ├── baseline.py        # パイプライン検証用の仮モデル（ResNet18 + MLP）
│   │   ├── trunk.py           # 全手法で共有: 画像・状態 → 観測トークン列
│   │   ├── act.py             # CVAE ヘッド（ACT 原著）
│   │   ├── denoiser.py        # Diffusion / Flow Matching の共有デノイザ
│   │   ├── diffusion.py       # Diffusion ヘッド（DDPM / DDIM）
│   │   └── flow_matching.py   # Flow Matching ヘッド（Euler / Heun）
│   ├── kinematics/            # 腕（ViperX 300、6 自由度）の運動学（第2回。NumPy のみ）
│   │   ├── transforms.py      # 回転行列・同次変換・回転ベクトル
│   │   ├── fk.py              # 順運動学（腕の寸法の定数を含む）
│   │   ├── jacobian.py        # 手先のヤコビアン
│   │   └── ik.py              # 逆運動学（減衰最小二乗法）
│   ├── gaze/                  # 注視（第2回。NumPy のみ）
│   │   ├── lookat.py          # 眼を注視点へ向ける回転
│   │   └── frames.py          # ワールド ⇄ 注視座標の変換、回転の 6D 表現
│   ├── visualize/
│   │   ├── compare.py         # ★ 条件ごとの評価結果を集め、比較表とグラフを作る
│   │   ├── summary.py         # ★ すべての評価結果を1つの一覧表（CSV）にまとめる
│   │   └── videos.py          # ★ 評価の動画を並べ、ラベルを付けて動画の素材を作る
│   └── exps/                  # 実験の実行に関わるもの
│       ├── sim.py             # gym-aloha の薄いラッパと、注視カメラの描画【借用: 物理シミュレータ】
│       ├── inference.py       # action chunking / temporal ensembling
│       ├── checkpoint.py      # ポリシーの組み立て・チェックポイントの保存と読み込み
│       ├── config.py          # ハイパーパラメータ（dataclass からコマンドライン引数を自動生成）
│       ├── train.py           # ★ 学習ループ（全手法で共通、PyTorch Lightning）
│       ├── evaluate.py        # ★ ロールアウト・成功率・動画保存（全手法で共通）
│       ├── replay_demo.py     # ★ デモをシミュレータで再生して検証する
│       ├── action_space.py    # 第2回: 行動の表し方の切り替え（関節角 / ワールド / 注視座標 A・B）と、評価の中の IK
│       ├── cameras.py         # 第2回: カメラ構成の切り替え（top / 描画し直した top / 注視 78°＋20° / 固定 78°＋20°）
│       ├── gaze_data.py       # ★ 第2回: デモを再生して、毎フレームのオラクルの注視点を記録し、注視カメラなどで描画し直す
│       └── check_env.py       # ★ 環境の動作確認（GPU / 描画 / 動画保存）
├── scripts/                   # 実行用のシェルスクリプト（★ のモジュールを実験の設定付きで呼ぶ）
├── tests/                     # 自作部品の単体テスト
├── docs/
│   ├── FEASIBILITY.md         # 第2回の事前検証（注視カメラ・視線の動き・隠れ・特異点）
│   ├── FEASIBILITY_INSERTION.md  # insertion の事前検証（初期配置の復元・デモの再生・視線の動き）
│   ├── figures/feasibility/   # 事前検証の図
│   └── EVALUATION.md          # 評価の出力（results.json・報酬・失敗の型）の読み方
├── pyproject.toml / uv.lock
├── notebooks/                 # 確認・分析用のスクリプト（Git には入れない）
├── runs/                      # 学習・評価の出力（Git には入れない）
└── outputs/                   # 比較表・グラフ・動画（Git には入れない）
```

### 構成の考え方

- **公平な比較を構造で保証する**: 全ポリシーが `policies/base.py` の共通インタフェースを実装するので、学習ループと評価は1つずつです。第2回で変えるのは入力の画像と行動の表し方で、ポリシーの外（データの作り方と、行動を関節角に戻す部分）に置きます。
- **借用部分をファイル単位で閉じ込める**: 借用は `data/dataset.py`、`nn/backbone.py`、`exps/sim.py` の3ファイルに限っています。

## 環境構築

### 動作環境

- Windows + WSL2（Ubuntu 24.04）+ Docker + VS Code Dev Containers
- NVIDIA GPU（開発には RTX 4090 Laptop 16GB を使用）
- Python 3.12 / PyTorch 2.14（CUDA 13.0）/ PyTorch Lightning 2.6 / gym-aloha 0.1.4

### セットアップ

1. VS Code でこのリポジトリを開き、「Reopen in Container」を実行します。コンテナの作成時に `uv sync` で依存ライブラリが入ります。
2. 環境の動作確認をします。`renderer:` に NVIDIA の GPU が表示され、最後に `ALL OK` と出れば成功です。

   ```bash
   bash scripts/check_env.sh
   ```

> **WSL2 で MuJoCo を GPU 描画するための設定**: `/dev/dxg` と `/usr/lib/wsl` をコンテナに渡し、Mesa の D3D12 ドライバ経由で EGL 描画を GPU に載せています。設定は [.devcontainer/devcontainer.json](.devcontainer/devcontainer.json) を参照してください。

## 実行方法

実行は `scripts/` のシェルスクリプトから行います。スクリプトの後ろに付けた引数はそのまま Python 側に渡り、スクリプト内の設定より優先されます。

```bash
# デモの再生検証（全50本）。初回のみデータセットのダウンロードと動画のデコード（約18GB のキャッシュ作成）が走る
bash scripts/replay_demo.sh

# ACT の学習（出力: runs/act/）。学習曲線は wandb のプロジェクト pai-advanced2 に記録される（要 WANDB_API_KEY）
bash scripts/train_act.sh
bash scripts/train_act.sh --steps 100 --name act_test --wandb-mode disabled   # 動作確認

# 第2回: デモを再生して注視点を記録し、注視カメラなどの画像を描画し直す（下の学習の前に一度だけ）
uv run python -m pai_act.exps.gaze_data --views top224 gaze78 gaze20 fixed78 fixed20
uv run python -m pai_act.exps.gaze_data --task insertion --views gaze78 gaze20 fixed78 fixed20

# 第2回: 行動の表し方（world / gaze_a / gaze_b）や、カメラ（top224 / fixed / gaze）を変えて学習する
bash scripts/train_act.sh --name act_gaze_b_s0 --action-space gaze_b --seed 0
bash scripts/train_act.sh --name act_cube_gaze_s0 --cameras gaze --seed 0
bash scripts/train_act.sh --name act_insertion_gaze_s0 --task insertion --cameras gaze --seed 0

# 評価: 50エピソードをロールアウトして成功率を測り、動画を保存する（項目の定義は docs/EVALUATION.md）
bash scripts/evaluate.sh --ckpt runs/act/ckpt_last.pt
# 学習に使っていない配置（シード 50〜199）での評価。既定の出力先は評価シードを変えても同じなので、--out-dir で分ける
bash scripts/evaluate.sh --ckpt runs/act_cube_gaze_s0/ckpt_last.pt --seed 50 --num-episodes 150 \
    --out-dir runs/act_cube_gaze_s0/eval_ckpt_last_s50n150
# insertion は 500 ステップで評価する
bash scripts/evaluate.sh --ckpt runs/act_insertion_gaze_s0/ckpt_last.pt --num-episodes 200 --max-steps 500

# 比較表とグラフ（outputs/compare/<プリセット名>/）
bash scripts/compare.sh --list

# 設定項目の一覧と既定値
uv run python -m pai_act.exps.train --help

# 単体テスト
uv run pytest
```

Diffusion / Flow Matching の学習・評価のオプションは、第1回の README を参照してください。

## 出典・参考文献

- EyeRobot 2.0: *Active Gaze for Precise Manipulation without Wrist Cameras.* [arXiv:2610.03710](https://arxiv.org/abs/2610.03710)、[プロジェクトページ](https://eyerobot2.github.io/)（このリポジトリが再現する考え方の元の論文）
- T. Z. Zhao, V. Kumar, S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.* RSS 2023. [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)（ACT の原著論文）
- データセット: [lerobot/aloha_sim_transfer_cube_human](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human)（MIT License）
- データセット: [lerobot/aloha_sim_insertion_human](https://huggingface.co/datasets/lerobot/aloha_sim_insertion_human)（MIT License）
- シミュレータ: [huggingface/gym-aloha](https://github.com/huggingface/gym-aloha)（Apache License 2.0）
- ACT 公式実装: [tonyzhaozh/act](https://github.com/tonyzhaozh/act)（MIT License）
- LeRobot: [huggingface/lerobot](https://github.com/huggingface/lerobot)（Apache License 2.0）

## ライセンス

このリポジトリには LICENSE ファイルを置いていません。使用したデータセットとソフトウェアのライセンスは、上の「出典・参考文献」に書いています。
