"""テストで共有する fixture。

運動学のテスト（test_fk.py・test_jacobian.py・test_ik.py・test_lookat.py）は、自作の計算を MuJoCo の値と比べる。
MuJoCo の運動学の計算（xpos・xmat・mj_jacBody など）を使ってよいのは、このように答え合わせをするテストの中だけ
（src/ では使わない。CLAUDE.md の「スクラッチ実装の線引き」）。
"""

from pathlib import Path

import gym_aloha
import mujoco
import numpy as np
import pytest

ARM_JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")


class Aloha:
    """gym-aloha の transfer cube のモデルを読み、腕の関節角を置いて運動学だけを計算する小さな道具。

    物理の時間発展（mj_step）はしない。関節角を qpos に書き、mj_kinematics でボディの姿勢を求めるだけ。
    """

    def __init__(self):
        xml = Path(gym_aloha.__file__).parent / "assets" / "bimanual_viperx_transfer_cube.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self._update()

    def _update(self) -> None:
        # mj_kinematics: ボディの姿勢（xpos・xmat）。mj_comPos: mj_jacBody が使う関節の運動の向き（cdof）
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def joint(self, side: str, name: str):
        return self.model.joint(f"vx300s_{side}/{name}")

    def body_id(self, side: str, name: str) -> int:
        """name は "shoulder_link" などのリンク名。"" なら腕の土台（vx300s_left / vx300s_right）。"""
        full = f"vx300s_{side}" + (f"/{name}" if name else "")
        return self.model.body(full).id

    def set_arm(self, side: str, q: np.ndarray) -> None:
        """片腕の 6 関節に角度を置き、全ボディの姿勢（xpos・xmat）を計算し直す。"""
        for name, angle in zip(ARM_JOINTS, q, strict=True):
            self.data.qpos[self.joint(side, name).qposadr[0]] = angle
        self._update()

    def body_pose(self, side: str, name: str) -> np.ndarray:
        """ボディのワールド座標での姿勢 (4, 4)。"""
        bid = self.body_id(side, name)
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[bid].reshape(3, 3)
        T[:3, 3] = self.data.xpos[bid]
        return T

    def joint_limits(self, side: str) -> np.ndarray:
        """片腕の 6 関節の可動範囲 (6, 2)。"""
        return np.array([self.joint(side, n).range for n in ARM_JOINTS])

    def random_arm(self, rng: np.random.Generator, side: str, margin: float = 0.3) -> np.ndarray:
        """可動範囲の中央 (1 - margin) の範囲から、片腕の関節角を一様に選ぶ。

        端に近いと IK が可動範囲に張り付きやすいので、既定では両端を 15% ずつ除く。
        """
        lim = self.joint_limits(side)
        mid, half = lim.mean(axis=1), (lim[:, 1] - lim[:, 0]) / 2 * (1 - margin)
        return mid + rng.uniform(-1, 1, 6) * half


@pytest.fixture(scope="module")
def aloha() -> Aloha:
    return Aloha()
