"""gaze/lookat.py のテスト。

uv run pytest tests/test_lookat.py -v
"""

import mujoco
import numpy as np
import pytest

from pai_act.gaze.lookat import EYE, look_at, to_mujoco_camera


def random_targets(n: int, seed: int = 0) -> np.ndarray:
    """キューブがありそうな範囲（机の上と、持ち上げた高さ）の注視点。(n, 3)"""
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [rng.uniform(-0.3, 0.3, n), rng.uniform(0.2, 0.8, n), rng.uniform(0.0, 0.4, n)]
    )


def test_is_rotation():
    """R が回転行列であること（RᵀR = I、det R = 1）。"""
    for p in random_targets(20):
        R = look_at(EYE, p)
        assert R.shape == (3, 3)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)


def test_axes_directions():
    """OpenCV 式の約束: z は眼から注視点への向き、x は水平（ワールドの z 成分が 0）、y は画像の下向き。"""
    for p in random_targets(20, seed=1):
        R = look_at(EYE, p)
        x, y, z = R[:, 0], R[:, 1], R[:, 2]
        d = (p - EYE) / np.linalg.norm(p - EYE)
        np.testing.assert_allclose(z, d, atol=1e-12)
        assert abs(x[2]) < 1e-12
        assert y[2] < 0  # 画像の下向き = ワールドでは下寄り


def test_example_values():
    """眼 (0, 0, 0.6) から真正面やや下 (0, 0.5, 0) を見るとき（数値例）。

    z = (0, 0.5, −0.6)/‖·‖、x = z × u の向きは (1, 0, 0)（+y を向いて立つと、右手は +x）、
    y = z × x = (0, −0.6, −0.5)/‖·‖（下向き、かつ手前向き）。
    """
    R = look_at(EYE, np.array([0.0, 0.5, 0.0]))
    n = np.hypot(0.5, 0.6)
    np.testing.assert_allclose(R[:, 0], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(R[:, 1], [0.0, -0.6 / n, -0.5 / n], atol=1e-12)
    np.testing.assert_allclose(R[:, 2], [0.0, 0.5 / n, -0.6 / n], atol=1e-12)


def test_target_maps_to_optical_axis():
    """注視点を眼の座標系 Rᵀ(p − e) で表すと、z 軸の上（x = y = 0、z = 距離）に来ること。"""
    for p in random_targets(10, seed=2):
        v = look_at(EYE, p).T @ (p - EYE)
        np.testing.assert_allclose(v, [0.0, 0.0, np.linalg.norm(p - EYE)], atol=1e-12)


def test_integer_and_list_inputs():
    """整数の配列やリストを渡しても、float の配列と同じ回転が返ること。

    z = target − eye が整数のままだと、z /= ‖z‖ のような書き戻しの割り算が型の変換で落ちる。
    """
    expected = look_at(np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]))
    np.testing.assert_allclose(
        look_at(np.array([0, 0, 1]), np.array([0, 1, 0]), np.array([0, 0, 1])), expected, atol=1e-12
    )
    # 型の宣言は np.ndarray だが、リストでも動くことをわざと確かめる
    from_lists = look_at([0, 0, 1], [0, 1, 0], [0, 0, 1])  # ty: ignore[invalid-argument-type]
    np.testing.assert_allclose(from_lists, expected, atol=1e-12)


@pytest.mark.parametrize(
    "eye, target",
    [
        ([0.0, 0.6, 0.8], [0.0, 0.6, 0.02]),  # top カメラの位置から真下（視線が −u と平行）
        ([0.0, 0.5, 0.0], [0.0, 0.5, 0.3]),  # 真上（視線が u と平行）
    ],
)
def test_parallel_to_up_raises(eye, target):
    """視線が上向き u と平行だと z × u = 0 で x が決まらない。NaN を返さず ValueError で止めること。"""
    with pytest.raises(ValueError):
        look_at(np.array(eye), np.array(target))


def test_same_point_raises():
    """眼と注視点が同じ点だと視線の向きが決まらない。NaN を返さず ValueError で止めること。"""
    with pytest.raises(ValueError):
        look_at(EYE, EYE.copy())


def test_to_mujoco_camera():
    """MuJoCo のカメラ（x 右・y 上・−z 前）の姿勢 [x, −y, −z] になること。回転行列のままであること。"""
    R = look_at(EYE, np.array([0.1, 0.4, 0.05]))
    M = to_mujoco_camera(R)
    np.testing.assert_allclose(M[:, 0], R[:, 0])
    np.testing.assert_allclose(M[:, 1], -R[:, 1])
    np.testing.assert_allclose(M[:, 2], -R[:, 2])
    assert np.linalg.det(M) == pytest.approx(1.0)


def test_mujoco_camera_looks_at_target(aloha):
    """シミュレータのカメラに姿勢を置くと、注視点がカメラの視線（−z）の上に、ワールドの上が画像の上に来ること。

    使っていない front_close カメラをワールドに固定し（docs/FEASIBILITY.md と同じ）、位置 e と姿勢を書き込む。
    描画はせず、MuJoCo が計算したカメラの姿勢（cam_xpos・cam_xmat）で確かめる。
    """
    m, d = aloha.model, aloha.data
    cam = m.camera("front_close").id
    # ワールド直下のカメラなので、cam_pos・cam_quat がワールド座標になる
    assert m.cam_bodyid[cam] == 0
    m.cam_mode[cam] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
    for p in random_targets(10, seed=3):
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, to_mujoco_camera(look_at(EYE, p)).flatten())
        m.cam_pos[cam], m.cam_quat[cam] = EYE, quat
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        C = d.cam_xmat[cam].reshape(3, 3)
        v = C.T @ (p - d.cam_xpos[cam])  # カメラの座標系での注視点
        np.testing.assert_allclose(v / np.linalg.norm(v), [0.0, 0.0, -1.0], atol=1e-9)
        assert C[:, 1] @ np.array([0.0, 0.0, 1.0]) > 0  # カメラの y（画像の上）がワールドの上寄り
