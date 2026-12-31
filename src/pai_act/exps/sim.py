"""gym-aloha（借用部分: 物理シミュレータ）を扱うための薄いラッパ。

gym-aloha は MuJoCo（dm_control）で ALOHA 双腕ロボットを再現し、Gymnasium の API で操作できるようにしたもの。

    env = make_env()
    obs, info = env.reset(seed=0)           # シードでキューブの初期位置が決まる
    obs, reward, terminated, truncated, info = env.step(action)

観測 obs（obs_type="pixels_agent_pos" のとき）:
    obs["pixels"]["top"] : 上方カメラの画像 (480, 640, 3) uint8
    obs["agent_pos"]     : 両腕の関節角 (14,) float64 … データセットの observation.state と同じ並び
行動 action: 両腕の目標関節角 (14,) … データセットの action と同じ並び・単位（exps/replay_demo.py で検証済み）
制御周期: 1ステップ = 0.02 秒（50Hz）。データセットの 1 フレームに対応する。
報酬: transfer cube では 0〜4 の段階（exps/evaluate.py の説明を参照）。4 で成功し terminated=True になる。
第2回: 注視カメラ・固定の狭い画角のカメラの描画（Renderer）もここに置く（シミュレータの描画は借用の範囲。
カメラ構成の定義は exps/cameras.py）。
PhysicsError: 物理計算が破綻したとき env.step が投げる例外（dm_control）。評価で捕まえて失敗として数えるため、ここから出す。
"""

from typing import cast

import gym_aloha  # noqa: F401  (gymnasium に環境を登録する)
import gymnasium as gym
import mujoco
import numpy as np
from dm_control.rl.control import PhysicsError
from gym_aloha.env import AlohaEnv
from gym_aloha.tasks.sim import BOX_POSE
from gym_aloha.utils import sample_insertion_pose
from numpy.typing import ArrayLike

from pai_act.exps.cameras import VIEWS
from pai_act.gaze.lookat import EYE, look_at, to_mujoco_camera

__all__ = [
    "PhysicsError"
]  # 評価（exps/evaluate.py）が捕まえる例外。dm_control を直接触らせないため

FREE_CAMERA = "front_close"  # 第2回: 姿勢を書き換えて使うカメラ（シーンの観測には使われていない）

ENV_IDS = {
    "transfer_cube": "gym_aloha/AlohaTransferCube-v0",
    "insertion": "gym_aloha/AlohaInsertion-v0",
}


def make_env(task: str = "transfer_cube", max_episode_steps: int = 400) -> gym.Env:
    """タスク名から gym-aloha の環境を作る。

    Args:
        task: ENV_IDS のキー。
        max_episode_steps: このステップ数に達すると step() が truncated=True を返す（打ち切り）。
            gym-aloha の既定は 300 ステップ（6秒）だが、人間のデモには 300 ステップ以降に成功するものが
            多い（50本中19本）ので、デモと同じ 400 を既定にしている。
    """
    return gym.make(ENV_IDS[task], obs_type="pixels_agent_pos", max_episode_steps=max_episode_steps)


def gaze_point(env: gym.Env, task: str = "transfer_cube") -> np.ndarray:
    """オラクルの注視点（ワールド座標、(3,) m）。物体の位置はシミュレータの真値を読んでよい（CLAUDE.md の線引き）。

    transfer_cube: キューブの中心（PLAN の D6）。
    insertion: ペグとソケットの中心の中点（D6。左右の手がそれぞれを持って近づけるので、両方を視野に入れる）。
    """
    physics = cast(AlohaEnv, env.unwrapped)._env.physics
    xpos = physics.named.data.xpos
    if task == "transfer_cube":
        return np.array(xpos["box"], dtype=np.float64)
    if task == "insertion":
        return (np.array(xpos["peg"], dtype=np.float64) + np.array(xpos["socket"])) / 2
    raise NotImplementedError(f"gaze_point: {task} の注視点はまだ配線していない")


def insertion_pose(seed: int) -> np.ndarray:
    """insertion を seed でリセットしたときのペグとソケットの初期姿勢 (14,) = [ペグ xyz, quat, ソケット xyz, quat]。

    env.reset(seed=seed) と同じ乱数で決まる（gym-aloha の sample_insertion_pose）。reset_with_box_pose に渡せる形。
    """
    return np.concatenate(sample_insertion_pose(seed)).astype(np.float64)


def reset_with_box_pose(env: gym.Env, box_pose: ArrayLike) -> dict:
    """キューブの初期姿勢 [x, y, z, qw, qx, qy, qz] を指定してリセットする（insertion ならペグとソケットの (14,)）。

    gym-aloha の reset() はシードから姿勢を乱数で決めてしまうため、
    同じ処理（グローバル変数 BOX_POSE を設定 → 内部の dm_control 環境を reset）を直接行う。
    デモの再生（exps/replay_demo.py）で、デモと同じ位置にキューブを置くために使う。

    Returns:
        リセット直後の観測（env.reset() の obs と同じ形）。
    """
    env.reset(seed=0)  # TimeLimit のステップ数カウンタを戻すため
    base = cast(AlohaEnv, env.unwrapped)  # TimeLimit などのラッパを外した gym-aloha 本体
    BOX_POSE[0] = np.asarray(box_pose, dtype=np.float64)
    raw_obs = base._env.reset()
    return base._format_raw_obs(raw_obs.observation)


def lookat_quat(target: np.ndarray) -> np.ndarray:
    """眼 EYE から target を見る MuJoCo のカメラの四元数 (4,) [w, x, y, z]。"""
    R_mj = to_mujoco_camera(look_at(EYE, np.asarray(target, dtype=np.float64)))
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(R_mj).ravel())
    return quat


class Renderer:
    """gym-aloha の環境の今の状態を、VIEWS のカメラで描画する。

    Args:
        env: make_env の環境（reset のあとも同じ physics を使い続けるので、作り直さない限り使い回せる）。
        fixed: 固定のカメラが見る点 (3,)。fixed78・fixed20 を描画しないなら None でよい。
    """

    def __init__(self, env: gym.Env, fixed: np.ndarray | None = None):
        self.env = env
        self.fixed = None if fixed is None else np.asarray(fixed, dtype=np.float64)
        self._setup()

    @property
    def physics(self):
        return cast(AlohaEnv, self.env.unwrapped)._env.physics

    def _setup(self) -> None:
        m = self.physics.model
        self.cam = m.name2id(FREE_CAMERA, "camera")
        # 既定では左手首の camera_focus を追う設定なので、ワールドに固定したカメラに変える
        m.cam_mode[self.cam] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
        m.cam_bodyid[self.cam] = 0
        m.cam_pos[self.cam] = EYE

    def render(self, view: str, gaze_point: np.ndarray | None = None) -> np.ndarray:
        """1 枚描画する。(H, W, 3) uint8。gaze_point はワールド座標の注視点 (3,)（aim が gaze のとき要る）。"""
        spec = VIEWS[view]
        h, w = spec.size
        ph = self.physics
        if spec.aim == "top":
            return ph.render(h, w, camera_id="top")
        if spec.aim == "gaze":
            assert gaze_point is not None, f"{view} の描画には注視点が要る"
            target = gaze_point
        else:
            assert self.fixed is not None, f"{view} の描画には固定の向き（fixed）が要る"
            target = self.fixed
        m = ph.model
        m.cam_quat[self.cam] = lookat_quat(target)
        m.cam_fovy[self.cam] = spec.fovy
        mujoco.mj_camlight(m.ptr, ph.data.ptr)  # data.cam_xpos・cam_xmat を書き換えた姿勢で更新する
        return ph.render(h, w, camera_id=self.cam)

    def render_views(
        self, views: tuple[str, ...], gaze_point: np.ndarray | None
    ) -> list[np.ndarray]:
        return [self.render(v, gaze_point) for v in views]
