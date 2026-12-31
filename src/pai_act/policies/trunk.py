"""全手法で共有する部分（trunk）: 画像の特徴マップと関節角 → 観測トークン列。

    feature (B, 512, h, w) ─ 1x1 Conv で 512 → d ─ (B, d, h, w) ─ 平らにする ─ (B, h*w, d)  … 画像トークン
    state_n (B, 14)        ─ Linear で 14 → d ───────────────────────────── (B, 1, d)    … 関節角トークン
                                                         連結 → tokens (B, 1 + h*w, d)
    位置: 関節角トークンは学習するベクトル、画像トークンは 2D sinusoidal → pos (1, 1 + h*w, d)

h, w は特徴マップの縦横のマス数。ResNet18 は畳み込みとプーリングの stride を重ねて縦横を 1/32 に
縮めるので（nn/backbone.py）、特徴マップの 1 マスは入力画像のおよそ 32x32 画素の領域に対応する。
ViT のように画像を 32x32 のパッチに切り分けるわけではないが、トークン 1 個 = 画像の 1 区画、と
みなせる点は同じ（ただし畳み込みを重ねているので、1 マスの特徴は周囲の画素の情報も含む）。
入力 480x640 の画像なら h, w = 480/32, 640/32 = 15, 20 なので、画像トークンは 300 個。
baseline（policies/baseline.py）は特徴マップを空間平均して位置の情報を捨てていたが、ここでは
300 個のトークンに 2D の位置を付けたまま Transformer に渡すので、「画像のどこに何があるか」を扱える。

ヘッド（ACT / Diffusion / Flow Matching）は、この観測トークン列に自分のトークン
（ACT なら潜在変数 z のトークン）を足して Transformer に入れる。trunk を全手法で共有することで、
比較実験で違うのはヘッドだけ、と言えるようにする。

画像バックボーン（ResNet18）は trunk ではなく、ポリシー直下の `self.backbone` に置く
（policies/base.py の約束: 学習ループがパラメータ名 "backbone." で見分けて学習率を下げるため）。
そのため trunk は画像ではなく特徴マップを受け取る。関節角の正規化もポリシー側で済ませてから渡す。
"""

import torch
from torch import nn

from pai_act.nn.backbone import ResNet18Backbone
from pai_act.nn.position import sinusoidal_2d
from pai_act.policies.base import STATE_DIM


class ObservationTrunk(nn.Module):
    """特徴マップと正規化済みの関節角から、観測トークン列と位置エンコーディングを作る。

    Args:
        d_model: トークンの次元数。
        in_channels: 特徴マップのチャンネル数（ResNet18 なら 512）。
    """

    def __init__(self, d_model: int, in_channels: int = ResNet18Backbone.out_channels):
        super().__init__()
        # Step 1: 画像特徴の射影 self.image_proj: nn.Conv2d(in_channels, d_model, kernel_size=1)
        #         1x1 畳み込み = 各画素の 512 次元ベクトルに、同じ Linear(512 → d_model) をかけるのと同じ
        self.image_proj = nn.Conv2d(in_channels, d_model, kernel_size=1)

        # Step 2: 関節角の射影 self.state_proj: nn.Linear(STATE_DIM, d_model)
        self.state_proj = nn.Linear(STATE_DIM, d_model)

        # Step 3: 関節角トークンの位置ベクトル self.state_pos（学習する）:
        #         nn.Parameter で形 (1, 1, d_model)。初期値は標準正規分布の乱数（torch.randn）
        #         （nn.Embedding の重みと同じ初期化。
        #         nn.Embedding(1, d) と同じだが、テストが state_pos をテンソルとして読むので nn.Parameter にする）
        self.state_pos = nn.Parameter(torch.randn(1, 1, d_model))

        # Step 4: d_model を self.d_model として保存する（forward で sinusoidal_2d に渡すため）
        self.d_model = d_model

    def forward(
        self, feature: torch.Tensor, state_n: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            feature: (B, in_channels, h, w) バックボーンの特徴マップ。
                第2回: 複数のカメラなら (B, V, in_channels, h, w)（V はカメラの枚数。注視なら V = 2 で [78°, 20°]）。
            state_n: (B, 14) 正規化済みの関節角。

        Returns:
            tokens: (B, 1 + h*w, d_model)  [関節角トークン, 画像トークン h*w 個] の順
                    複数のカメラなら (B, 1 + V*h*w, d_model)  [関節角, カメラ 0 の h*w 個, カメラ 1 の h*w 個, ...]
            pos: (1, 1 + h*w, d_model)     tokens と同じ順の位置エンコーディング
                 （バッチ内で共通なので先頭の次元は 1。足すときにブロードキャストされる）
                 複数のカメラなら (1, 1 + V*h*w, d_model)
        """
        # ---- 第2回: 複数のカメラ（GAZE_IMPLEMENTATION.md の 9.。12/18 にユーザーが決定: ACT 公式実装と同じ入れ方）----
        # feature が 5 次元 (B, V, C, h, w) のとき。4 次元 (B, C, h, w) のときは下の Step 1〜4 のまま
        # （Diffusion・Flow Matching と、top 1 枚の構成はこちら。V = 1 の 5 次元と同じ結果になるようにする）。
        if feature.dim() == 5:
            # 【解説】形状の流れ（数値例: B = 8、V = 2、C = 512、h = w = 7、d = 512）
            #   入力 feature                                 (B, V, C, h, w)      (8, 2, 512, 7, 7)
            #   カメラをバッチの軸にまとめる                 (B*V, C, h, w)       (16, 512, 7, 7)
            #   self.image_proj（1x1 畳み込み）              (B*V, d, h, w)       (16, 512, 7, 7)
            #   各画像の中をトークンにする（Step 1 と同じ）  (B*V, h*w, d)        (16, 49, 512)
            #   サンプルごとにカメラのトークンをつなぐ       (B, V*h*w, d)        (8, 98, 512)
            #   関節角トークンを先頭に足す（Step 7）         (B, 1 + V*h*w, d)    (8, 99, 512)
            #   → ACT の _decode で z トークンがさらに先頭に付き、Encoder に入るのは 100 トークン
            #   （カメラごとに feature[:, v] を取り出して 1 枚ずつ射影し、最後に dim=1 で連結しても同じ結果。
            #     その場合は各カメラが (B, C, h, w) → (B, d, h, w) → (B, h*w, d) になり、V 個を連結する）
            #
            # 【解説】並べ替えでサンプルとカメラを混ぜない（まとめてかける場合）
            #   - (B, V, ...) → (B*V, ...) にまとめた軸の番号は b*V + v
            #     （0: サンプル 0 のカメラ 0、1: サンプル 0 のカメラ 1、2: サンプル 1 のカメラ 0、…）
            #   - (B, V*h*w, d) に戻すときは、メモリ上の並びが「b → v → マス → d」になっている形から戻す。
            #     そうすればサンプル b の 98 個は「カメラ 0 の 49 個 → カメラ 1 の 49 個」の順に並ぶ
            #   - d の軸が途中にある形（例: (B*V, d, h*w)）のまま V とマスの軸をまとめても、形だけは合う。
            #     中身はチャンネルとトークンが入り混じるので、test_multi_view_shapes_and_order
            #     （各カメラのトークンが、そのカメラ 1 枚を 4 次元で渡したときと一致するか）で落ちる
            #
            # 【解説】Step 6 の位置
            #   - sinusoidal_2d(h, w, d) の (h*w, d) を、どのカメラにも同じものとして V 回つなぐ
            #     → (V*h*w, d) → 先頭に軸を足して (1, V*h*w, d)。その先頭に self.state_pos をつなぐのは Step 4 と同じ
            #   - トークン k（0〜97）の位置は、マス k mod 49 の位置。例: k = 3 と k = 52 は同じ位置ベクトル
            #     （カメラを区別する埋め込みがないので、2 枚を見分ける手がかりは特徴の中身だけ。理解チェック問 2）
            #
            # 【解説】V = 1 の 5 次元が 4 次元と一致すること
            #   上の手順どおりなら、V = 1 では並べ替えが何もしない操作になり Step 1〜4 と同じ結果になる
            #   （test_single_view_5d_equals_4d）。V = 1 のための特別な分岐は要らない
            #
            # Step 5: 各カメラの特徴マップに同じ self.image_proj をかけ、それぞれ (B, h*w, d) にしてから、
            #         カメラの順にトークンの軸で連結して画像トークン (B, V*h*w, d) にする
            #         （カメラ 0 の h*w 個 → カメラ 1 の h*w 個。各カメラの中は Step 1 と同じ行優先）
            #         1x1 畳み込みはカメラごとに分けなくてよい: (B, V, C, h, w) → (B*V, C, h, w) にすればまとめてかけられる
            view_tokens_list = []
            for v in range(feature.shape[1]):
                view_tokens = self.image_proj(feature[:, v])  # (B, d, h, w)
                view_tokens = view_tokens.flatten(2).transpose(1, 2)  # (B, d, h*w)->(B, h*w, d)
                view_tokens_list.append(view_tokens)
            image_tokens = torch.cat(view_tokens_list, dim=1)  # (B, V*h*w, d)
            # Step 6: 画像トークンの位置は、どのカメラにも同じ sinusoidal_2d(h, w, d) を使い、V 回繰り返して (1, V*h*w, d) にする
            #         カメラを区別する埋め込みは足さない（ACT 公式実装・LeRobot と同じ）
            view_pos_list = []
            feature_h, feature_w = feature.shape[3], feature.shape[4]
            for _ in range(feature.shape[1]):
                pos = sinusoidal_2d(
                    feature_h, feature_w, self.d_model, device=feature.device
                )  # (h*w, d)
                pos = pos.unsqueeze(0)  # (1, h*w, d)
                view_pos_list.append(pos)
            image_pos = torch.cat(view_pos_list, dim=1)  # (1, V*h*w, d)

            # Step 7: Step 2〜4 と同じく、関節角トークンとその位置を先頭に連結して返す
            state_token = self.state_proj(state_n).unsqueeze(1)  # (B, 14) -> (B, d) -> (B, 1, d)
            tokens = torch.cat([state_token, image_tokens], dim=1)  # (B, 1 + V*h*w, d)
            pos = torch.cat([self.state_pos, image_pos], dim=1)  # ([1, 1, d] + [1, V*h*w, d])

            # 画像の大きさの目安: 224×224 なら特徴マップは 7×7 なので、2 枚で画像トークンは 98 個（top 480×640 は 300 個）
            return tokens, pos

        # Step 1: 画像特徴を射影し、(B, d, h, w) → (B, h*w, d) にする
        feature_proj = self.image_proj(feature)  # (B, d, h, w)
        feature_proj = feature_proj.flatten(2).transpose(1, 2)  # (B, d, h*w)->(B, h*w, d)

        # Step 2: 関節角を射影し、(B, d) → (B, 1, d) にする
        state_proj = self.state_proj(state_n)  # (B, d)
        state_proj = state_proj.unsqueeze(1)  # (B, 1, d)

        # Step 3: [関節角, 画像] の順に、トークンの軸（dim=1）で連結して tokens にする
        tokens = torch.cat([state_proj, feature_proj], dim=1)  # ([B, 1, d] + [B, h*w, d])

        # Step 4: 画像トークンの位置 sinusoidal_2d(h, w, d_model) を作り（device は feature に合わせる）、
        #         (1, h*w, d) にしてから、関節角トークンの位置 self.state_pos と連結して pos にする
        feature_h, feature_w = feature.shape[2], feature.shape[3]
        pos = sinusoidal_2d(feature_h, feature_w, self.d_model, device=feature.device)  # (h*w, d)
        pos = pos.unsqueeze(0)  # (1, h*w, d)
        pos = torch.cat([self.state_pos, pos], dim=1)  # ([1, 1, d] + [1, h*w, d])

        return tokens, pos
