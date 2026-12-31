"""注視点を基準にした手先の姿勢の表し方（PLAN の D3〜D5）と、回転の 6D 表現（D4）。

手先の姿勢（ワールド座標）は、位置 g と回転 R_g をまとめて次のように書く（g は gripper の頭文字）:
    T_world→手先 = [[R_g, g], [0, 1]]
    g:   手先の位置。形は (3,)、単位はメートル。
    R_g: 手先の回転。形は (3, 3)。

注視座標系: 回転が look-at の R、原点が origin の座標系。ワールドから見たその姿勢は
    T_world→gaze = [[R, origin], [0, 1]]                       … gaze_frame
原点は 2 通りを切り替えて比べる（D3）:
    A: origin = 眼 e       → 手先の位置 g_A = Rᵀ (g − e)
    B: origin = 注視点 p   → 手先の位置 g_B = Rᵀ (g − p)
手先の姿勢 T_world→手先 を注視座標で表すと
    T_gaze→手先 = (T_world→gaze)⁻¹ @ T_world→手先 = [[Rᵀ R_g, Rᵀ (g − origin)], [0, 1]]   … world_to_gaze
戻すときは左から T_world→gaze を掛ける                                                   … gaze_to_world

origin は注視座標系の原点の位置（ワールド座標。形は (3,)、単位はメートル）。
R は look_at(e, p) で決まるが、原点は別に指定する。
[a; b] は a の下に b を縦に積む記法。[q; 1] は点 q の末尾に 1 を付けた 4 次元（同次座標）で、
[[R, o], [0, 1]] @ [q; 1] = [R q + o; 1] のように、回転と平行移動を 1 つの行列の積で書ける。
逆は (T_world→gaze)⁻¹ = [[Rᵀ, −Rᵀ o], [0, 1]]（o = origin）。
式の導出（記法、末尾の 1 の役割、逆行列、ブロックごとの積）は docs/frames_derivation.pptx の 2〜6 枚目、
A と B の差（奥行きだけ）は docs/gaze_frames.pptx の 18 枚目。

ポリシーは注視座標の手先の姿勢を出し、実行の前にワールド座標に戻して IK にかける。
座標系（R と origin）は、チャンクを予測した時点の値で固定する（D5。temporal ensembling で、
違う時刻に予測したチャンクを平均するときに、同じワールド座標どうしで平均するため）。

回転の 6D 表現（D4。Zhou et al. 2019）: 回転行列の 1 列目と 2 列目を並べた 6 次元 [r₁; r₂]。
    R = [r₁ r₂ r₃] の各列は、回した座標系の x, y, z 軸の向き（長さ 1 で互いに直交）。
    右手系では r₃ = r₁ × r₂ なので、r₁ と r₂ だけで回転が 1 つに決まる。
    戻すとき（グラム・シュミットの直交化。a₁ = v[:3]、a₂ = v[3:]）:
        b₁ = a₁ / ‖a₁‖
        b₂ = (a₂ − (b₁·a₂) b₁) / ‖a₂ − (b₁·a₂) b₁‖     … a₂ から b₁ の成分を引いて、b₁ に直交させる
        b₃ = b₁ × b₂
        R = [b₁ b₂ b₃]
    b₁, b₂, b₃ は長さ 1 で互いに直交し、右手系になる（a₁ ≈ 0 か a₂ ∥ a₁ のときは ValueError で止める）。
    ネットワークの出力や平均した 6D は直交でも長さ 1 でもないが、この手順で回転行列に戻せる。
    四元数は q と −q が同じ回転を表すので、回帰や平均で壊れる。オイラー角は ±180° で値が飛ぶ。
    図解（列の意味、直交化の数値例、b₁〜b₃ の性質、四元数・オイラー角との比較）は
    docs/frames_derivation.pptx の 7〜14 枚目。

手先の姿勢のベクトル（pose_to_vec）: [位置 3; 6D 6] の 9 次元。片腕の行動はこれにグリッパー 1 を足した 10 次元、
両腕で 20 次元（グリッパーを足して並べるのは配線の側。exps/ で行う）。

このモジュールの関数は、先頭に任意の次元（チャンクの長さ k など）が付いた配列をまとめて扱える:
    (..., 4, 4)、(..., 3, 3)、(..., 6)、(..., 9)。R と origin はチャンク全体で 1 つ（(3, 3) と (3,)）。

参考: PLAN_final_project.md の「注視座標の定義」/
      Y. Zhou, C. Barnes, J. Lu, J. Yang, H. Li "On the Continuity of Rotation Representations in Neural Networks"
      （CVPR 2019）。
"""

import numpy as np

from pai_act.kinematics.transforms import inv_transform, make_transform

EPS = 1e-6  # rot_from_6d で ‖a₁‖ と ‖c‖ を 0 とみなすしきい値（長さそのもので比べる）


def gaze_frame(R: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """注視座標系の姿勢 T_world→gaze。

    Args:
        R: (3, 3) look_at の回転。
        origin: (3,) 原点（A なら眼、B なら注視点）。ワールド座標。

    Returns:
        (4, 4)
    """
    # Step 1: R と origin から同次変換を作って返す
    htm_matrix = make_transform(R, origin)

    return htm_matrix


def world_to_gaze(T_world: np.ndarray, R: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """ワールド座標の姿勢を、注視座標で表す。

    Args:
        T_world: (..., 4, 4) ワールド座標の姿勢。
        R: (3, 3) 注視の回転。
        origin: (3,) 注視座標の原点。

    Returns:
        (..., 4, 4) 注視座標の姿勢 = (T_world→gaze)⁻¹ @ T_world
    """
    # Step 1: gaze_frame の逆を左から掛けて返す（@ は先頭の次元をブロードキャストする）
    gaze_frame_inv_matrix = inv_transform(gaze_frame(R, origin))
    return gaze_frame_inv_matrix @ T_world


def gaze_to_world(T_gaze: np.ndarray, R: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """注視座標の姿勢を、ワールド座標に戻す（world_to_gaze の逆）。

    Args:
        T_gaze: (..., 4, 4) 注視座標の姿勢。
        R: (3, 3) 注視の回転（チャンクを予測した時点の値）。
        origin: (3,) 注視座標の原点（同上）。

    Returns:
        (..., 4, 4) ワールド座標の姿勢 = T_world→gaze @ T_gaze
    """
    # Step 1: gaze_frame を左から掛けて返す
    return gaze_frame(R, origin) @ T_gaze


def rot_to_6d(R: np.ndarray) -> np.ndarray:
    """回転行列 → 6D 表現（1 列目と 2 列目を、この順に並べる）。

    Args:
        R: (..., 3, 3)

    Returns:
        (..., 6) [R の 1 列目 (3,); R の 2 列目 (3,)]
    """
    # Step 1: R[..., :, 0] と R[..., :, 1] を最後の軸で連結して返す
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def rot_from_6d(v: np.ndarray) -> np.ndarray:
    """6D 表現 → 回転行列（グラム・シュミットの直交化）。v は直交でも単位長でもなくてよい。

    Args:
        v: (..., 6) 前半 3 つが a₁、後半 3 つが a₂。

    Returns:
        (..., 3, 3) 列が b₁, b₂, b₃ の回転行列。

    Raises:
        ValueError: 1 つでも ‖a₁‖ < EPS か、‖c‖ = ‖a₂ − (b₁·a₂) b₁‖ < EPS のとき
            （a₁ ≈ 0、または a₂ が a₁ とほぼ平行か a₂ ≈ 0 で、b₁ か b₂ の向きが決まらない）。
            長さそのもので比べる（6D の列は長さ 1 前後なので、a₁ と a₂ の角度 θ ≈ 0.00006° 未満で止まる）。
            ネットワークの出力がちょうどこうなることはまずなく、起きたら周りのバグ（正規化の戻し忘れ・
            スライスのずれなど）を疑う。NaN や壊れた行列を IK に流さないように、その場で止める
            （lookat.py の特異点と同じ扱い）。
    """
    # Step 1: a₁ = v[..., :3]、a₂ = v[..., 3:] に分ける
    a1 = v[..., :3]
    a2 = v[..., 3:]
    # Step 2: b₁ = a₁ / ‖a₁‖（ノルムは最後の軸でとり、keepdims=True で形をそろえる）
    a1_norm = np.linalg.norm(a1, axis=-1, keepdims=True)
    if np.any(a1_norm < EPS):
        raise ValueError(f"a₁ の長さが 0 です: a₁={a1}")
    b1 = a1 / a1_norm
    # Step 3: a₂ から b₁ の成分 (b₁·a₂) b₁ を引き、正規化して b₂ にする（内積も最後の軸で和をとる）
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2_norm = np.linalg.norm(b2, axis=-1, keepdims=True)
    if np.any(b2_norm < EPS):
        raise ValueError(f"a₂ が a₁ と平行です: a₁={a1}, a₂={a2}")
    b2 = b2 / b2_norm
    # Step 4: b₃ = b₁ × b₂（np.cross は最後の軸で外積をとる）
    b3 = np.cross(b1, b2, axis=-1)
    # Step 5: b₁, b₂, b₃ を列として並べて返す（np.stack(..., axis=-1)）
    return np.stack([b1, b2, b3], axis=-1)


def pose_to_vec(T: np.ndarray) -> np.ndarray:
    """姿勢 → 9 次元 [位置 3; 6D 6]。

    Args:
        T: (..., 4, 4)

    Returns:
        (..., 9)
    """
    # Step 1: 位置 T[..., :3, 3] と、回転 T[..., :3, :3] の 6D 表現を、最後の軸で連結して返す
    position = T[..., :3, 3]
    rotation_6d = rot_to_6d(T[..., :3, :3])

    return np.concatenate([position, rotation_6d], axis=-1)


def vec_to_pose(v: np.ndarray) -> np.ndarray:
    """9 次元 [位置 3; 6D 6] → 姿勢。6D はグラム・シュミットで回転行列に戻す。

    Args:
        v: (..., 9)

    Returns:
        (..., 4, 4)
    """
    # Step 1: 出力 (..., 4, 4) を 0 で用意する（形は v.shape[:-1] + (4, 4)）
    T = np.zeros(v.shape[:-1] + (4, 4))
    # Step 2: 左上 3×3 に rot_from_6d(v[..., 3:])、右上の列に v[..., :3]、右下の要素に 1 を入れて返す
    T[..., :3, :3] = rot_from_6d(v[..., 3:])
    T[..., :3, 3] = v[..., :3]
    T[..., 3, 3] = 1

    return T
