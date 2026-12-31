"""kinematics/transforms.py のテスト。

uv run pytest tests/test_transforms.py -v
"""

import mujoco
import numpy as np
import pytest

from pai_act.kinematics.transforms import (
    inv_transform,
    log_rot,
    make_transform,
    rot_axis_angle,
    skew,
)


def random_unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def test_skew_is_cross_product():
    """skew(a) @ b が外積 a × b になること。反対称（skew(a)ᵀ = −skew(a)）であること。"""
    rng = np.random.default_rng(0)
    for _ in range(10):
        a, b = rng.normal(size=3), rng.normal(size=3)
        S = skew(a)
        assert S.shape == (3, 3)
        np.testing.assert_allclose(S @ b, np.cross(a, b), atol=1e-12)
        np.testing.assert_allclose(S.T, -S, atol=1e-12)


def test_rot_axis_angle_basic_axes():
    """z 軸まわりに 90° 回すと、x 軸が y 軸に移る（右ねじの向き）。x・y 軸まわりも同様。"""
    Rz = rot_axis_angle(np.array([0.0, 0.0, 1.0]), np.pi / 2)
    np.testing.assert_allclose(Rz @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    Rx = rot_axis_angle(np.array([1.0, 0.0, 0.0]), np.pi / 2)
    np.testing.assert_allclose(Rx @ [0, 1, 0], [0, 0, 1], atol=1e-12)
    Ry = rot_axis_angle(np.array([0.0, 1.0, 0.0]), np.pi / 2)
    np.testing.assert_allclose(Ry @ [0, 0, 1], [1, 0, 0], atol=1e-12)


def test_rot_axis_angle_matches_mujoco():
    """任意の軸・角度で、MuJoCo の軸角 → 四元数 → 回転行列と一致すること。回転行列であること。"""
    rng = np.random.default_rng(1)
    for _ in range(20):
        axis, angle = random_unit(rng), rng.uniform(-np.pi, np.pi)
        R = rot_axis_angle(axis, angle)
        quat, mat = np.zeros(4), np.zeros(9)
        mujoco.mju_axisAngle2Quat(quat, axis, angle)
        mujoco.mju_quat2Mat(mat, quat)
        np.testing.assert_allclose(R, mat.reshape(3, 3), atol=1e-12)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)


def test_make_transform_layout():
    """左上 3×3 が R、右上の列が t、最下行が [0, 0, 0, 1] であること。点の変換が R p + t になること。"""
    rng = np.random.default_rng(2)
    R, t = rot_axis_angle(random_unit(rng), 0.7), rng.normal(size=3)
    T = make_transform(R, t)
    assert T.shape == (4, 4)
    np.testing.assert_allclose(T[:3, :3], R)
    np.testing.assert_allclose(T[:3, 3], t)
    np.testing.assert_allclose(T[3], [0, 0, 0, 1])
    p = rng.normal(size=3)
    np.testing.assert_allclose((T @ np.append(p, 1.0))[:3], R @ p + t, atol=1e-12)


def test_inv_transform():
    """T と逆を掛けると単位行列になること（左右どちらから掛けても）。np.linalg.inv と一致すること。"""
    rng = np.random.default_rng(3)
    for _ in range(10):
        T = make_transform(rot_axis_angle(random_unit(rng), rng.uniform(-3, 3)), rng.normal(size=3))
        Ti = inv_transform(T)
        np.testing.assert_allclose(Ti @ T, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(T @ Ti, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(Ti, np.linalg.inv(T), atol=1e-12)


def test_log_rot_inverts_rot_axis_angle():
    """log_rot(rot_axis_angle(a, θ)) = θ a（回転ベクトル）。0 < θ < π − 0.01 の範囲。"""
    rng = np.random.default_rng(4)
    for _ in range(50):
        axis, angle = random_unit(rng), rng.uniform(0.0, np.pi - 0.01)
        np.testing.assert_allclose(log_rot(rot_axis_angle(axis, angle)), angle * axis, atol=1e-9)


def test_log_rot_small_angle():
    """回転がほぼ 0 でも、0 ÷ 0 で NaN にならないこと。単位行列なら 0 ベクトル。

    IK は誤差が 0 に近づくまで繰り返すので、この場合を必ず通る。
    """
    np.testing.assert_allclose(log_rot(np.eye(3)), np.zeros(3), atol=1e-12)
    axis = np.array([0.0, 0.6, 0.8])
    for angle in (1e-4, 1e-7, 1e-10):
        w = log_rot(rot_axis_angle(axis, angle))
        assert np.all(np.isfinite(w))
        np.testing.assert_allclose(w, angle * axis, atol=1e-12)
