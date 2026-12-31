"""look-at: 眼の位置 e から注視点 p へ向ける回転を作る（PLAN の D1・D2）。

注視の回転 R = [x y z]（列が眼の座標軸を、ワールド座標で表したもの）。OpenCV のカメラと同じ約束にする:
    z: 前（眼から注視点への向き）、x: 画像の右、y: 画像の下

    z = (p − e) / ‖p − e‖
    x = (z × u) / ‖z × u‖        u = (0, 0, 1)（ワールドの上向き）
    y = z × x

視線の向き z だけでは、視線のまわりにどれだけ回っているか（画像の傾き）が決まらない。
「x を水平にする（x は u に直交）」と決めると 1 つに決まる。z が u と平行（真上や真下を見る）だと z × u = 0 で
決まらなくなるので、眼は注視点の真上に来ない位置に置く。

眼の位置 EYE = (0, 0, 0.6) は、gym-aloha の angle カメラと同じ。作業域（机の中央 y ≈ 0.5）を手前上から見る
（top カメラ (0, 0.6, 0.8) は机の中央の真上なので、真下のキューブを見ると上の特異点にはまる）。

MuJoCo のカメラは x 右・y 上・−z 前なので、カメラに書き込む姿勢は [x, −y, −z]（to_mujoco_camera）。
この約束で注視点が画像の中心に写ることは、事前検証で確かめた（docs/FEASIBILITY.md の「注視カメラ」）。

参考: PLAN_final_project.md の「注視座標の定義」/ 講義「空間の記述と変換」。
"""

import numpy as np

EYE = np.array([0.0, 0.0, 0.6])  # 眼の位置（ワールド座標、m）。D1
UP = np.array([0.0, 0.0, 1.0])  # ワールドの上向き
EPS = 1e-6  # 長さ 0 とみなすしきい値。‖z × up‖ = sin θ なので、θ ≈ 0.00006° 未満で止まる


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray = UP) -> np.ndarray:
    """眼 eye から target を見る回転 R = [x y z]（OpenCV 式: x 右・y 下・z 前）。

    Args:
        eye: (3,) 眼の位置（ワールド座標）。
        target: (3,) 注視点（ワールド座標）。
        up: (3,) ワールドの上向き。

    Returns:
        (3, 3) 列が x, y, z の回転行列。
    """
    # 入力の型で正規化が落ちないようにするための型変換
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    # Step 1: z = target − eye を正規化する
    z = target - eye
    z_norm = np.linalg.norm(z)
    if z_norm < EPS:
        # 眼と注視点が同じ点: 視線の向きが決まらない
        raise ValueError(f"眼と注視点が同じ点です: eye={eye}, target={target}")
    z /= z_norm
    # Step 2: x = z × up を正規化する
    x = np.cross(z, up)
    x_norm = np.linalg.norm(x)  # = sin θ（θ は視線 z と上向き up のなす角）
    if x_norm < EPS:
        # 視線が up と平行（真上・真下）: x の向き（画像の傾き）が決まらない
        raise ValueError(f"視線が上向きと平行です（look-at の特異点）: eye={eye}, target={target}")
    x /= x_norm
    # Step 3: y = z × x（z と x が直交する単位ベクトルなので、正規化しなくても単位ベクトル）
    y = np.cross(z, x)
    # Step 4: x, y, z を列として並べて返す（np.stack(..., axis=1) または np.column_stack）
    r = np.stack([x, y, z], axis=1)

    return r


def to_mujoco_camera(R: np.ndarray) -> np.ndarray:
    """OpenCV 式の回転 [x y z] を、MuJoCo のカメラの姿勢 [x, −y, −z] にする。

    Args:
        R: (3, 3) look_at の出力。

    Returns:
        (3, 3) MuJoCo のカメラの姿勢（cam_xmat と同じ意味）。
    """
    # Step 1: 2 列目と 3 列目の符号を反転させた行列を返す（R を書き換えずに、新しい配列を作る）
    r_mujoco = R @ np.diag(
        [1, -1, -1]
    )  # @演算では結果を新しい配列として返すので、R は書き換えられない
    return r_mujoco
