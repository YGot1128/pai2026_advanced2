"""gaze/frames.py のテスト。

uv run pytest tests/test_frames.py -v
"""

import numpy as np
import pytest

from pai_act.gaze.frames import (
    gaze_frame,
    gaze_to_world,
    pose_to_vec,
    rot_from_6d,
    rot_to_6d,
    vec_to_pose,
    world_to_gaze,
)
from pai_act.gaze.lookat import EYE, look_at
from pai_act.kinematics.transforms import make_transform, rot_axis_angle


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    return rot_axis_angle(axis / np.linalg.norm(axis), rng.uniform(-np.pi, np.pi))


def random_pose(rng: np.random.Generator) -> np.ndarray:
    return make_transform(random_rotation(rng), rng.normal(scale=0.3, size=3))


CUBE = np.array([0.05, 0.45, 0.02])  # 注視点（キューブの中心）の例


@pytest.fixture
def r_gaze() -> np.ndarray:
    """眼から CUBE を見る注視の回転。look_at（6.）を使う。

    モジュールの読み込み時ではなく、テストの中で呼ぶ（look_at が未実装でも、ほかのテストの収集が止まらないように）。
    """
    return look_at(EYE, CUBE)


def test_gaze_frame(r_gaze):
    """注視座標系の姿勢（ワールドから見た）: 回転が R、原点が origin の同次変換。"""
    T = gaze_frame(r_gaze, CUBE)
    assert T.shape == (4, 4)
    np.testing.assert_allclose(T, make_transform(r_gaze, CUBE))


@pytest.mark.parametrize("origin", [EYE, CUBE], ids=["A_eye", "B_target"])
def test_world_to_gaze_formula(origin, r_gaze):
    """位置は Rᵀ(g − origin)、回転は Rᵀ R_g になること（PLAN の D3）。"""
    rng = np.random.default_rng(0)
    for _ in range(10):
        T = random_pose(rng)
        G = world_to_gaze(T, r_gaze, origin)
        assert G.shape == (4, 4)
        np.testing.assert_allclose(G[:3, 3], r_gaze.T @ (T[:3, 3] - origin), atol=1e-12)
        np.testing.assert_allclose(G[:3, :3], r_gaze.T @ T[:3, :3], atol=1e-12)
        np.testing.assert_allclose(G[3], [0, 0, 0, 1])


def test_origin_examples(r_gaze):
    """注視点そのものの位置は、原点 B では 0、原点 A では視線の上の (0, 0, 眼からの距離) になる。"""
    T = make_transform(np.eye(3), CUBE)
    np.testing.assert_allclose(world_to_gaze(T, r_gaze, CUBE)[:3, 3], np.zeros(3), atol=1e-12)
    dist = np.linalg.norm(CUBE - EYE)
    np.testing.assert_allclose(world_to_gaze(T, r_gaze, EYE)[:3, 3], [0, 0, dist], atol=1e-12)


@pytest.mark.parametrize("origin", [EYE, CUBE], ids=["A_eye", "B_target"])
def test_round_trip(origin, r_gaze):
    """ワールド → 注視座標 → ワールドで 1e-9 以下の誤差で戻ること。"""
    rng = np.random.default_rng(1)
    for _ in range(10):
        T = random_pose(rng)
        np.testing.assert_allclose(
            gaze_to_world(world_to_gaze(T, r_gaze, origin), r_gaze, origin), T, atol=1e-9
        )


def test_batched_frames(r_gaze):
    """先頭に任意の次元（チャンクの長さなど）が付いた (..., 4, 4) をまとめて変換できること。"""
    rng = np.random.default_rng(2)
    Ts = np.stack([random_pose(rng) for _ in range(6)]).reshape(2, 3, 4, 4)
    G = world_to_gaze(Ts, r_gaze, EYE)
    assert G.shape == (2, 3, 4, 4)
    np.testing.assert_allclose(G[1, 2], world_to_gaze(Ts[1, 2], r_gaze, EYE), atol=1e-12)
    np.testing.assert_allclose(gaze_to_world(G, r_gaze, EYE), Ts, atol=1e-9)


def test_rot_to_6d_layout():
    """6D 表現は回転行列の 1 列目と 2 列目を、この順に並べたもの。単位行列なら [1, 0, 0, 0, 1, 0]。"""
    np.testing.assert_allclose(rot_to_6d(np.eye(3)), [1, 0, 0, 0, 1, 0])
    R = random_rotation(np.random.default_rng(3))
    v = rot_to_6d(R)
    assert v.shape == (6,)
    np.testing.assert_allclose(v[:3], R[:, 0])
    np.testing.assert_allclose(v[3:], R[:, 1])


def test_rot_6d_round_trip():
    """回転行列 → 6D → 回転行列で元に戻ること。"""
    rng = np.random.default_rng(4)
    for _ in range(20):
        R = random_rotation(rng)
        np.testing.assert_allclose(rot_from_6d(rot_to_6d(R)), R, atol=1e-12)


def test_rot_from_6d_any_vector_gives_rotation():
    """ネットワークの出力のように、直交でも単位長でもない 6D から作っても、回転行列になること（グラム・シュミット）。

    1 列目は 1 つ目の 3 次元を正規化した向きになり、大きさを何倍しても結果は変わらない。
    """
    rng = np.random.default_rng(5)
    for _ in range(20):
        v = rng.normal(size=6)
        R = rot_from_6d(v)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)
        np.testing.assert_allclose(R[:, 0], v[:3] / np.linalg.norm(v[:3]), atol=1e-12)
        np.testing.assert_allclose(rot_from_6d(3.0 * v), R, atol=1e-12)


@pytest.mark.parametrize(
    "v",
    [
        [0, 0, 0, 0, 1, 0],  # a₁ = 0: b₁ の向きが決まらない
        [1, 0, 0, 2, 0, 0],  # a₂ ∥ a₁（同じ向き）: c = 0 で b₂ が決まらない
        [1, 0, 0, -3, 0, 0],  # a₂ ∥ a₁（逆向き）
        [0.3, -0.2, 0.5, 0, 0, 0],  # a₂ = 0: c = 0。‖c‖ / ‖a₂‖ で判定すると 0 / 0 で見逃す
        [2, 1, -1, 4, 2, -2],  # a₂ = 2 a₁: 丸め誤差で c ≈ 1e-15。NaN にならず壊れた行列になる
    ],
    ids=["a1_zero", "parallel", "antiparallel", "a2_zero", "parallel_rounding"],
)
def test_rot_from_6d_degenerate_raises(v):
    """退化した 6D（a₁ = 0、a₂ が a₁ と平行）では、NaN や壊れた行列を返さず ValueError で止めること。

    lookat.py の特異点と同じ扱い。ネットワークの出力がちょうどこうなることはまずなく、
    起きたら周りのバグ（正規化の戻し忘れ・スライスのずれなど）を疑うべきなので、その場で知らせる。
    """
    with pytest.raises(ValueError):
        rot_from_6d(np.array(v, dtype=float))


def test_rot_from_6d_degenerate_in_batch_raises():
    """(..., 6) の中に 1 つでも退化したものがあれば ValueError になること。"""
    vs = np.random.default_rng(8).normal(size=(2, 3, 6))
    vs[1, 2] = [1, 2, 3, 2, 4, 6]
    with pytest.raises(ValueError):
        rot_from_6d(vs)


def test_rot_from_6d_nearly_parallel_ok():
    """平行に近くても、しきい値より離れていれば止めずに回転行列を返すこと（a₁ と a₂ の角度 0.001 rad）。"""
    th = 1e-3
    R = rot_from_6d(np.array([1, 0, 0, np.cos(th), np.sin(th), 0]))
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(R[:, 1], [0, 1, 0], atol=1e-9)


def test_rot_6d_batched():
    """(..., 3, 3) ⇄ (..., 6) をまとめて変換できること。"""
    rng = np.random.default_rng(6)
    Rs = np.stack([random_rotation(rng) for _ in range(8)]).reshape(2, 4, 3, 3)
    v = rot_to_6d(Rs)
    assert v.shape == (2, 4, 6)
    np.testing.assert_allclose(rot_from_6d(v), Rs, atol=1e-12)


def test_pose_vec():
    """姿勢 (..., 4, 4) ⇄ 9 次元 [位置 3, 6D 6] の往復と並び順。"""
    rng = np.random.default_rng(7)
    T = random_pose(rng)
    v = pose_to_vec(T)
    assert v.shape == (9,)
    np.testing.assert_allclose(v[:3], T[:3, 3])
    np.testing.assert_allclose(v[3:], rot_to_6d(T[:3, :3]))
    np.testing.assert_allclose(vec_to_pose(v), T, atol=1e-12)
    Ts = np.stack([random_pose(rng) for _ in range(5)])
    vs = pose_to_vec(Ts)
    assert vs.shape == (5, 9)
    np.testing.assert_allclose(vec_to_pose(vs), Ts, atol=1e-12)
