"""片腕の手先のヤコビアン: 関節角速度 q̇ (6,) → 手先の速度 [v; ω] (6,)。どちらもワールド座標。

    [v; ω] = J(q) q̇        J: (6, 6)。上 3 行が手先の位置の速度 v、下 3 行が手先の角速度 ω。列は関節（JOINT_NAMES の順）

i 列目は関節 i に対応し、関節 i だけを速さ 1 [rad/s] で回したときの手先の速度を表す。
ALOHA の腕の 6 関節はどれも回転関節（軸のまわりを回る関節）なので、i 列目は次のように書ける:
    ω_i = 関節 i の軸のワールド座標での向き（単位ベクトル）
    p_i = 関節 i の位置（ワールド座標）
    J[:3, i] = ω_i × (p_手先 − p_i)    … 軸まわりの円運動の速度
    J[3:, i] = ω_i                     … 手先はその軸まわりに速さ 1 で回る

特異点: 列どうしが平行になる（独立でなくなる）と J の最小特異値が 0 になり、ある向きには手先を動かせなくなる。
ALOHA の腕では、wrist_angle = 0 のとき forearm_roll と wrist_rotate の軸が一直線にそろい、その 2 関節の列が同じになる
（docs/FEASIBILITY.md の「手首の特異点」。右腕はデモの約 13% の時間この近くを通る）。

MuJoCo の mj_jacBody（tests/test_jacobian.py の答え合わせの相手）と同じ並び・同じ座標系。

参考: 講義「運動学」/ K. M. Lynch, F. C. Park "Modern Robotics" 5章。
"""

import numpy as np

from pai_act.kinematics.fk import JOINT_AXES, forward_kinematics


def jacobian(q: np.ndarray, side: str) -> np.ndarray:
    """手先（camera_focus）のヤコビアン。

    Args:
        q: (6,) 関節角 [rad]。
        side: "left" または "right"。

    Returns:
        (6, 6) 上 3 行: 位置、下 3 行: 回転。ワールド座標。
    """
    # Step 1: frames = forward_kinematics(q, side) で各リンクと手先の姿勢を求め、手先の位置 p_手先 を取り出す
    frames = forward_kinematics(q, side)
    p_ee = frames[6, :3, 3]  # 手先の位置（ワールド座標）
    # Step 2: i = 0〜5 について、関節 i の軸のワールド座標での向き ω_i = frames[i, :3, :3] @ JOINT_AXES[i] と、
    #         位置 p_i = frames[i, :3, 3] を求める
    jacobian = np.zeros((6, 6))
    for i in range(len(JOINT_AXES)):
        omega_i = (
            frames[i, :3, :3] @ JOINT_AXES[i]
        )  # 関節 i の軸のワールド座標での向き（単位ベクトル）
        position_i = frames[i, :3, 3]
        # Step 3: J[:3, i] = ω_i × (p_手先 − p_i)、J[3:, i] = ω_i を入れて返す
        jacobian[:3, i] = np.cross(omega_i, p_ee - position_i)  # 軸まわりの円運動の速度
        jacobian[3:, i] = omega_i

    # for文を使わずにnp.einsumを使うver
    # step 1からstep 3までをまとめて書くと以下のようになる
    # frames = forward_kinematics(q, side)  # (7, 4, 4) ワールド座標
    # p_ee = frames[6, :3, 3]  # (3,) 手先の位置
    # R = frames[:6, :3, :3]  # (6, 3, 3) 関節 0〜5 のリンクの向き
    # p = frames[:6, :3, 3]  # (6, 3) 関節 0〜5 の位置

    # omega = np.einsum("ijk,ik->ij", R, JOINT_AXES)  # (6, 3) 各関節の軸（ワールド座標）
    # v = np.cross(omega, p_ee - p)  # (6, 3) 各関節を 1 rad/s で回したときの手先の速度

    # jacobian = np.zeros((6, 6))
    # jacobian[:3] = v.T  # (3, 6) 列が関節になるように転置する
    # jacobian[3:] = omega.T  # (3, 6)

    return jacobian
