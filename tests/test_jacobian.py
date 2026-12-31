"""kinematics/jacobian.py のテスト。答え合わせの相手は MuJoCo の mj_jacBody と、FK の数値微分。

uv run pytest tests/test_jacobian.py -v
"""

import mujoco
import numpy as np
import pytest

from pai_act.kinematics.fk import EE_NAME, JOINT_NAMES, SIDES, ee_pose
from pai_act.kinematics.jacobian import jacobian
from pai_act.kinematics.transforms import log_rot


def mujoco_jacobian(aloha, side: str, q: np.ndarray) -> np.ndarray:
    """MuJoCo が計算した手先のヤコビアンから、その腕の 6 関節に対応する列だけを取り出す。(6, 6)"""
    aloha.set_arm(side, q)
    m, d = aloha.model, aloha.data
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacBody(m, d, jacp, jacr, aloha.body_id(side, EE_NAME))
    cols = [aloha.joint(side, n).dofadr[0] for n in JOINT_NAMES]
    return np.vstack([jacp[:, cols], jacr[:, cols]])


@pytest.mark.parametrize("side", SIDES)
def test_matches_mujoco(aloha, side):
    """ランダムな関節角で、MuJoCo の mj_jacBody（上 3 行: 位置、下 3 行: 回転。ワールド座標）と一致すること。"""
    rng = np.random.default_rng(0 if side == "left" else 1)
    for _ in range(20):
        q = aloha.random_arm(rng, side, margin=0.0)
        J = jacobian(q, side)
        assert J.shape == (6, 6)
        np.testing.assert_allclose(J, mujoco_jacobian(aloha, side, q), atol=1e-9)


@pytest.mark.parametrize("side", SIDES)
def test_matches_finite_difference(aloha, side):
    """関節角を少しずつ動かしたときの手先の変化（中心差分）と一致すること。

    位置の列は (p(q + h e_i) − p(q − h e_i)) / 2h、回転の列は log(R(q + h e_i) R(q − h e_i)ᵀ) / 2h。
    MuJoCo を使わずに、ヤコビアンの定義（関節角を動かしたときの手先の速度）そのものと比べる。
    """
    rng = np.random.default_rng(2)
    h = 1e-6
    for _ in range(5):
        q = aloha.random_arm(rng, side)
        J = jacobian(q, side)
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = h
            Tp, Tm = ee_pose(q + dq, side), ee_pose(q - dq, side)
            np.testing.assert_allclose(J[:3, i], (Tp[:3, 3] - Tm[:3, 3]) / (2 * h), atol=1e-6)
            np.testing.assert_allclose(
                J[3:, i], log_rot(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * h), atol=1e-6
            )


def test_wrist_singularity():
    """右腕で wrist_angle = 0 のとき、forearm_roll と wrist_rotate の列の回転の部分が同じ軸になり、
    最小特異値がほぼ 0 になること（docs/FEASIBILITY.md の「手首の特異点」）。"""
    q = np.array([0.3, -0.5, 0.4, 0.2, 0.0, -0.3])
    J = jacobian(q, "right")
    np.testing.assert_allclose(J[3:, 3], J[3:, 5], atol=1e-12)
    assert np.linalg.svd(J, compute_uv=False)[-1] < 1e-6
    q[4] = 0.5
    assert np.linalg.svd(jacobian(q, "right"), compute_uv=False)[-1] > 1e-3
