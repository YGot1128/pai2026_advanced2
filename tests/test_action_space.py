"""第2回の配線（exps/action_space.py）のテスト: 行動の表し方の変換・IK での戻し・学習サンプルの作り方。

ユーザーが書いた kinematics/・gaze/ が正しいことは、それぞれのテストで確かめてある。ここでは呼び方（配線）を確かめる。
"""

import numpy as np
import pytest
import torch

from pai_act.exps.action_space import (
    EE_ACTION_DIM,
    ActionSpaceChunkDataset,
    IKController,
    fit_action_norm,
    joints_to_world,
    space_to_world,
    world_to_space,
)
from pai_act.exps.checkpoint import build_policy
from pai_act.exps.config import TrainConfig
from pai_act.gaze.frames import vec_to_pose
from pai_act.gaze.lookat import EYE
from pai_act.kinematics.fk import ee_pose

# デモの初期姿勢に近い、両腕の目標関節角（左 6・左グリッパー・右 6・右グリッパー）
Q0 = np.array([0.0, -0.96, 1.16, 0.0, -0.3, 0.0, 0.02, 0.0, -0.96, 1.16, 0.0, -0.3, 0.0, 0.02])


def random_actions(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = Q0 + rng.uniform(-0.3, 0.3, (n, 14))
    a[:, [6, 13]] = rng.uniform(0.0, 0.05, (n, 2))
    return a


def test_joints_to_world_matches_fk():
    """20 次元の並び（左 [位置 3, 6D 6, グリッパー], 右 [同じ]）と、FK の値が合う。"""
    a = random_actions(3)
    v = joints_to_world(a)
    assert v.shape == (3, EE_ACTION_DIM)
    for i in range(3):
        for side, pose_sl, arm_sl, g in (
            ("left", slice(0, 9), slice(0, 6), 6),
            ("right", slice(10, 19), slice(7, 13), 13),
        ):
            np.testing.assert_allclose(vec_to_pose(v[i, pose_sl]), ee_pose(a[i, arm_sl], side))
            assert v[i, pose_sl.stop] == a[i, g]


@pytest.mark.parametrize("space", ["world", "gaze_a", "gaze_b"])
def test_space_roundtrip(space):
    """ワールド → 表し方 → ワールドで元に戻る（グリッパーはそのまま）。"""
    v = joints_to_world(random_actions(5))
    p = np.array([0.1, 0.5, 0.02])
    back = space_to_world(world_to_space(v, space, p), space, p)
    np.testing.assert_allclose(back, v, atol=1e-9)


def test_gaze_origins():
    """B では注視点にある手先の位置が 0、A では (0, 0, d)。A と B の差は手先によらず (0, 0, d)（7. の理解チェック）。"""
    p = np.array([0.1, 0.5, 0.02])
    v = joints_to_world(random_actions(4))
    v[0, 0:3] = p
    a, b = world_to_space(v, "gaze_a", p), world_to_space(v, "gaze_b", p)
    d = np.linalg.norm(p - EYE)
    np.testing.assert_allclose(b[0, 0:3], 0.0, atol=1e-12)
    np.testing.assert_allclose(a[:, 0:3] - b[:, 0:3], np.tile([0.0, 0.0, d], (4, 1)), atol=1e-12)
    np.testing.assert_allclose(a[:, 3:9], b[:, 3:9])  # 回転は A と B で同じ


def test_ik_controller_recovers_pose():
    """ワールド座標の手先を IK で関節角に戻すと、FK が元の手先に一致し、グリッパーはそのまま。

    評価と同じく、前のステップの解から解くので、目標は少しずつ動く軌道にする（1 ステップ最大 0.03 rad）。
    """
    goal = random_actions(1, seed=1)[0]
    a = Q0 + np.linspace(0.0, 1.0, 10)[:, None] * (goal - Q0)
    v = joints_to_world(a)
    ik = IKController()
    ik.reset(Q0)
    for i in range(10):
        q = ik(v[i])
        for side, sl, pose_sl in (
            ("left", slice(0, 6), slice(0, 9)),
            ("right", slice(7, 13), slice(10, 19)),
        ):
            np.testing.assert_allclose(
                ee_pose(q[sl], side)[:3, 3], vec_to_pose(v[i, pose_sl])[:3, 3], atol=2e-4
            )
        np.testing.assert_allclose(q[[6, 13]], a[i, [6, 13]])
    assert ik.stats()["calls"] == 20


class FakeSource:
    """ChunkDataset が使う属性だけを持つ入れ物（2 エピソード × 6 フレーム）。"""

    def __init__(self):
        n = 12
        self.action = random_actions(n, seed=2).astype(np.float32)
        self.state = self.action.copy()
        self.images = np.zeros((n, 8, 8, 3), dtype=np.uint8)
        self.ranges = [(0, 6), (6, 12)]


@pytest.mark.parametrize("space", ["world", "gaze_b"])
def test_chunk_dataset_fixes_frame_at_start(space):
    """チャンクの全ステップを、開始時刻の注視点の座標系で表す（D5）。エピソード外は最後のフレームで埋める。"""
    src = FakeSource()
    world = joints_to_world(src.action)
    points = np.stack([[0.05 * i, 0.5, 0.02] for i in range(12)])  # フレームごとに違う注視点
    ds = ActionSpaceChunkDataset(src, [1], 4, space, world, points)
    sample = ds[3]  # エピソード 1 の 4 フレーム目（全体の 9）。10, 11 のあとは 11 で埋める
    expected = world_to_space(world[[9, 10, 11, 11]], space, points[9])
    np.testing.assert_allclose(sample["action"].numpy(), expected, atol=1e-6)
    assert sample["action_is_pad"].tolist() == [False, False, False, True]
    assert sample["action"].dtype == torch.float32


@pytest.mark.parametrize("rot_norm", ["zscore", "identity"])
def test_act_with_ee_action_space(rot_norm):
    """ACT が 20 次元の行動で学習・推論でき、identity では 6D の正規化が恒等になる。"""
    cfg = TrainConfig(
        policy="act",
        action_space="gaze_b",
        chunk_size=4,
        d_model=32,
        num_heads=2,
        dim_feedforward=64,
        num_encoder_layers=1,
        num_vae_encoder_layers=1,
    )
    policy = build_policy(cfg, pretrained_backbone=False)
    src = FakeSource()
    ds = ActionSpaceChunkDataset(
        src, [0, 1], 4, "gaze_b", joints_to_world(src.action), np.tile([0.1, 0.5, 0.02], (12, 1))
    )
    fit_action_norm(policy, ds, rot_norm, stride=1)
    rot = np.r_[3:9, 13:19]
    if rot_norm == "identity":
        assert torch.all(policy.action_norm.mean[rot] == 0)
        assert torch.all(policy.action_norm.std[rot] == 1)
    batch = {
        "image": torch.randint(0, 256, (2, 3, 64, 96), dtype=torch.uint8),
        "state": torch.randn(2, 14),
        "action": torch.stack([ds[0]["action"], ds[1]["action"]]),
        "action_is_pad": torch.zeros(2, 4, dtype=torch.bool),
    }
    policy.compute_loss(batch)["loss"].backward()
    assert policy.eval().predict_chunk(batch).shape == (2, 4, EE_ACTION_DIM)


def test_ee_action_space_requires_act():
    with pytest.raises(ValueError):
        build_policy(TrainConfig(policy="baseline", action_space="world"), False)
