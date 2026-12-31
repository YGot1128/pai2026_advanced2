"""kinematics/fk.py のテスト。答え合わせの相手は MuJoCo のボディの姿勢（data.xpos・data.xmat）。

uv run pytest tests/test_fk.py -v
"""

import numpy as np
import pytest

from pai_act.kinematics.fk import (
    BASE_POS,
    EE_NAME,
    EE_OFFSET,
    JOINT_AXES,
    JOINT_LIMITS,
    JOINT_NAMES,
    LINK_NAMES,
    LINK_OFFSETS,
    SIDES,
    base_transform,
    ee_pose,
    forward_kinematics,
)


@pytest.mark.parametrize("side", SIDES)
def test_constants_match_mjcf(aloha, side):
    """Step 1 の定数が、MuJoCo が読み込んだモデルの値と一致すること。

    FK が合わないときに、定数の書き写し違いか、変換の掛け方の誤りかを切り分けるためのテスト。
    """
    m = aloha.model
    np.testing.assert_allclose(BASE_POS[side], m.body_pos[aloha.body_id(side, "")], atol=1e-12)
    for i, link in enumerate(LINK_NAMES):
        np.testing.assert_allclose(
            LINK_OFFSETS[i], m.body_pos[aloha.body_id(side, link)], atol=1e-12
        )
    np.testing.assert_allclose(EE_OFFSET, m.body_pos[aloha.body_id(side, EE_NAME)], atol=1e-12)
    for i, name in enumerate(JOINT_NAMES):
        np.testing.assert_allclose(JOINT_AXES[i], aloha.joint(side, name).axis, atol=1e-12)
    np.testing.assert_allclose(JOINT_LIMITS, aloha.joint_limits(side), atol=1e-12)


@pytest.mark.parametrize("side", SIDES)
def test_base_transform(aloha, side):
    """腕の土台の姿勢が MuJoCo と一致すること（右腕は z 軸まわりに BASE_YAW だけ回っている）。

    BASE_YAW は MJCF では回転角ではなく euler 属性で書かれているので、角度どうしではなく姿勢で比べる。
    """
    np.testing.assert_allclose(base_transform(side), aloha.body_pose(side, ""), atol=1e-9)


@pytest.mark.parametrize("side", SIDES)
def test_zero_pose(aloha, side):
    """関節角がすべて 0 のとき、各リンクと手先の姿勢が MuJoCo と一致すること。"""
    q = np.zeros(6)
    aloha.set_arm(side, q)
    frames = forward_kinematics(q, side)
    assert frames.shape == (7, 4, 4)
    for i, name in enumerate((*LINK_NAMES, EE_NAME)):
        np.testing.assert_allclose(frames[i], aloha.body_pose(side, name), atol=1e-9, err_msg=name)


@pytest.mark.parametrize("side", SIDES)
def test_random_poses(aloha, side):
    """ランダムな関節角で、各リンクと手先の姿勢が MuJoCo と一致すること。"""
    rng = np.random.default_rng(0 if side == "left" else 1)
    for _ in range(20):
        q = aloha.random_arm(rng, side, margin=0.0)
        aloha.set_arm(side, q)
        frames = forward_kinematics(q, side)
        for i, name in enumerate((*LINK_NAMES, EE_NAME)):
            np.testing.assert_allclose(
                frames[i], aloha.body_pose(side, name), atol=1e-9, err_msg=name
            )
        np.testing.assert_allclose(ee_pose(q, side), frames[-1])


def test_one_joint_at_a_time(aloha):
    """1 つの関節だけを動かしたときに一致すること。どの関節の扱いが違うかを見つけやすくするため。"""
    for i, name in enumerate(JOINT_NAMES):
        q = np.zeros(6)
        q[i] = 0.8
        aloha.set_arm("left", q)
        np.testing.assert_allclose(
            ee_pose(q, "left"), aloha.body_pose("left", EE_NAME), atol=1e-9, err_msg=name
        )
