"""kinematics/ik.py のテスト。答え合わせは、FK で作った目標の姿勢に IK で戻れるか（往復）。

uv run pytest tests/test_ik.py -v
"""

import numpy as np
import pytest

from pai_act.kinematics.fk import JOINT_LIMITS, SIDES, ee_pose
from pai_act.kinematics.ik import IKResult, pose_error, solve_ik
from pai_act.kinematics.transforms import log_rot, make_transform, rot_axis_angle


def test_pose_error_zero_for_same_pose():
    """目標と今の姿勢が同じなら、誤差は 0 ベクトル。"""
    T = make_transform(rot_axis_angle(np.array([0.0, 0.6, 0.8]), 0.9), np.array([0.1, 0.5, 0.2]))
    e = pose_error(T, T)
    assert e.shape == (6,)
    np.testing.assert_allclose(e, np.zeros(6), atol=1e-12)


def test_pose_error_components():
    """上 3 つは位置の差（目標 − 今）、下 3 つはワールド座標の回転の差 log(R_目標 R_今ᵀ)。

    回転の差をワールド座標で表すのは、ヤコビアンの下 3 行（角速度）がワールド座標だから。
    """
    rng = np.random.default_rng(0)
    Rc = rot_axis_angle(np.array([1.0, 0.0, 0.0]), 0.4)
    Rd = rot_axis_angle(np.array([0.0, 0.0, 1.0]), 0.3)  # ワールドの z 軸まわりに 0.3 rad 足す
    tc, tt = rng.normal(size=3), rng.normal(size=3)
    e = pose_error(make_transform(Rd @ Rc, tt), make_transform(Rc, tc))
    np.testing.assert_allclose(e[:3], tt - tc, atol=1e-12)
    np.testing.assert_allclose(e[3:], [0.0, 0.0, 0.3], atol=1e-12)
    np.testing.assert_allclose(e[3:], log_rot(Rd), atol=1e-12)


@pytest.mark.parametrize("side", SIDES)
def test_round_trip(aloha, side):
    """ランダムな関節角 q* → FK → IK（初期値は q* から ±0.1 rad ずらす）で、手先の姿勢が戻ること。

    関節角そのものが q* に戻ることは求めない（同じ手先の姿勢になる関節角は 1 つとは限らない）。
    """
    rng = np.random.default_rng(0 if side == "left" else 1)
    for _ in range(30):
        q_true = aloha.random_arm(rng, side)
        q_init = q_true + rng.uniform(-0.1, 0.1, 6)
        target = ee_pose(q_true, side)
        result = solve_ik(target, q_init, side)
        assert isinstance(result, IKResult)
        assert result.converged
        assert result.q.shape == (6,)
        e = pose_error(target, ee_pose(result.q, side))
        assert np.linalg.norm(e[:3]) < 1e-4  # 0.1 mm
        assert np.linalg.norm(e[3:]) < 1e-3  # 約 0.06°
        assert result.pos_err == pytest.approx(np.linalg.norm(e[:3]), abs=1e-12)
        assert result.rot_err == pytest.approx(np.linalg.norm(e[3:]), abs=1e-12)


def test_already_at_target():
    """初期値がすでに目標の姿勢なら、更新せずに（反復 0 回で）収束したと返すこと。"""
    q = np.array([0.2, -0.4, 0.5, 0.1, 0.6, -0.2])
    result = solve_ik(ee_pose(q, "left"), q, "left")
    assert result.converged
    assert result.iters == 0
    np.testing.assert_allclose(result.q, q)


def test_does_not_modify_q_init():
    """渡した初期値の配列を書き換えないこと（呼び出し側が前のステップの関節角として使い回すため）。"""
    q_true = np.array([0.2, -0.4, 0.5, 0.1, 0.6, -0.2])
    q_init = q_true + 0.05
    copy = q_init.copy()
    solve_ik(ee_pose(q_true, "left"), q_init, "left")
    np.testing.assert_array_equal(q_init, copy)


def test_near_wrist_singularity(aloha):
    """右腕で wrist_angle = 0（手首の特異点）の姿勢を目標にしても、発散せず（NaN にならず）手先が戻ること。

    ヤコビアンの逆行列をそのまま使うと、この姿勢の近くで関節角の更新が非常に大きくなる。
    減衰最小二乗法なら更新の大きさが抑えられる。
    """
    rng = np.random.default_rng(2)
    for _ in range(30):
        q_true = aloha.random_arm(rng, "right")
        q_true[4] = 0.0
        q_init = q_true + rng.uniform(-0.1, 0.1, 6)
        result = solve_ik(ee_pose(q_true, "right"), q_init, "right")
        assert np.all(np.isfinite(result.q))
        assert result.pos_err < 1e-3
        assert result.rot_err < 1e-2


def test_unreachable_target_stays_in_limits():
    """腕が届かない目標でも、NaN にならず、関節角が可動範囲に収まり、converged = False を返すこと。"""
    q_init = np.zeros(6)
    target = make_transform(np.eye(3), np.array([-0.469, 0.5, 2.0]))  # 土台の 2 m 上
    result = solve_ik(target, q_init, "left", max_iters=50)
    assert not result.converged
    assert result.iters == 50
    assert np.all(np.isfinite(result.q))
    assert np.all(result.q >= JOINT_LIMITS[:, 0] - 1e-12)
    assert np.all(result.q <= JOINT_LIMITS[:, 1] + 1e-12)
