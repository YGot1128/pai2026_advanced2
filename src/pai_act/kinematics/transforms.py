"""回転行列と同次変換の基本の部品。FK・IK・注視座標の変換のすべてで使う。

回転行列 R (3, 3): 列が「回した後の座標軸を、元の座標系で表したもの」。RᵀR = I、det R = 1。
同次変換 T (4, 4): 回転 R と並進 t を 1 つの行列にまとめたもの。
    T = [[R, t],
         [0, 1]]
    点 p を [p, 1] と 4 次元にすると、T @ [p, 1] = [R p + t, 1] で「回してからずらす」が掛け算 1 回になる。
    T_AB を「座標系 B の姿勢を座標系 A で表したもの」と読むと、T_AB @ T_BC = T_AC（内側の B が打ち消し合う）。

軸まわりの回転（ロドリゲスの式）: 単位ベクトル a のまわりに θ 回す回転は
    R = I + sin θ · [a]× + (1 − cos θ) · [a]×²
    [a]× は外積を行列で書いたもの（skew(a)）。[a]× b = a × b。

回転ベクトル（log_rot）: R を「軸 a まわりに θ」と見たときの θ a (3,)。IK で回転の誤差を 3 次元で表すのに使う。
    θ = arccos((tr R − 1) / 2)
    θ a = θ / (2 sin θ) · [R₃₂ − R₂₃, R₁₃ − R₃₁, R₂₁ − R₁₂]

参考: 講義「空間の記述と変換」/ K. M. Lynch, F. C. Park "Modern Robotics" 3章。
"""

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    """外積を行列で表す: skew(a) @ b = a × b。

    Args:
        v: (3,)

    Returns:
        (3, 3) の反対称行列 [[0, −v₃, v₂], [v₃, 0, −v₁], [−v₂, v₁, 0]]
    """
    # Step 1: 上の形の (3, 3) の配列を作って返す

    skewed_matrix = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

    return skewed_matrix


def rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """単位ベクトル axis のまわりに angle [rad] 回す回転行列（ロドリゲスの式）。

    回転の向きは右ねじ（軸の向きに親指を向けたとき、ほかの指が巻く向きが正）。

    Args:
        axis: (3,) 回転軸。単位ベクトルを渡す前提（関節の軸は (1, 0, 0) などの単位ベクトル）。
        angle: 回転角 [rad]。

    Returns:
        (3, 3)
    """
    # Step 1: K = skew(axis)
    K = skew(axis)
    # Step 2: R = I + sin(angle) K + (1 − cos(angle)) K @ K を返す
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

    return R


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """回転 R と並進 t から同次変換を作る。

    Args:
        R: (3, 3)
        t: (3,)

    Returns:
        (4, 4) [[R, t], [0, 0, 0, 1]]
    """
    # Step 1: 単位行列 (4, 4) を用意し、左上 3×3 に R、右上の列（[:3, 3]）に t を入れて返す
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    return T


def inv_transform(T: np.ndarray) -> np.ndarray:
    """同次変換の逆。np.linalg.inv を使わず、回転行列の逆が転置であることを使う。

    Args:
        T: (4, 4)

    Returns:
        (4, 4) [[Rᵀ, −Rᵀ t], [0, 1]]
    """
    # Step 1: T から R（左上 3×3）と t（右上の列）を取り出す
    R = T[:3, :3]
    t = T[:3, 3]
    # Step 2: make_transform(Rᵀ, −Rᵀ t) を返す
    inv_T = make_transform(R.T, -R.T @ t)

    return inv_T


def log_rot(R: np.ndarray) -> np.ndarray:
    """回転行列を回転ベクトル θ a (3,) にする（rot_axis_angle の逆）。

    θ が 0 に近いと sin θ ≈ 0 で割ることになり、0 ÷ 0 になる。θ → 0 で θ / (2 sin θ) → 1/2 なので、
    θ が十分小さい（例: 1e-6 未満）ときは係数を 1/2 にする。
    θ が π に近いときも sin θ ≈ 0 で精度が落ちるが、IK で使う誤差の回転は小さいので、ここでは扱わない
    （テストは θ < π − 0.01 の範囲）。

    Args:
        R: (3, 3)

    Returns:
        (3,) 回転ベクトル。向きが回転軸、大きさが回転角 θ [rad]（0 ≤ θ < π）。
    """
    # Step 1: cos θ = (tr R − 1) / 2 を計算する。数値誤差で [−1, 1] をはみ出すと arccos が NaN になるので、
    #         np.clip で [−1, 1] に収めてから θ = arccos(cos θ) とする
    cos_theta = (np.trace(R) - 1) / 2
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    # Step 2: w = [R₃₂ − R₂₃, R₁₃ − R₃₁, R₂₁ − R₁₂]（0 始まりの添字では R[2, 1] − R[1, 2] など）を作る
    #         （w = 2 sin θ · a になっている）
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    # Step 3: θ が小さければ w / 2、そうでなければ θ / (2 sin θ) · w を返す
    if theta < 1e-6:
        return w / 2
    else:
        return (theta / (2 * np.sin(theta))) * w
