"""第2回: 行動の表し方の切り替え（関節角 / ワールド座標の手先 / 注視座標の手先 A・B）。

ポリシー（ACT）の中は変えず、ポリシーの外で行動を変換する（README の「構成の考え方」、PLAN の D3〜D5）。

    action_space   行動ベクトル（ポリシーが学ぶ・出す値）
    joint          (14,) 第1回と同じ目標関節角 [左 6, 左グリッパー, 右 6, 右グリッパー]
    world          (20,) [左 9, 左グリッパー, 右 9, 右グリッパー]。9 = [位置 3; 6D 回転 6]（ワールド座標）
    gaze_a         (20,) 同じ並びで、手先の姿勢を注視座標（原点: 眼）で表す
    gaze_b         (20,) 同じ並びで、手先の姿勢を注視座標（原点: 注視点）で表す

手先は camera_focus（kinematics/fk.py）。左右の腕は同じ 1 つの注視座標で表し、グリッパーはスカラーのまま（PLAN の D3 の下）。
状態の入力（observation.state）は、どの表し方でも関節角 14 次元のまま（12/16 にユーザーが決定。行動の表し方の効果だけを比べるため）。

学習（ActionSpaceChunkDataset）:
    時刻 t のサンプルの目標 action[t..t+k-1] を、FK でワールド座標の手先にし、
    時刻 t の注視点で決まる 1 つの注視座標で表す（D5: チャンクを予測した時点の座標系で固定）。
評価（exps/evaluate.py）:
    予測したチャンクを、予測した時刻の注視点でワールド座標に戻す → temporal ensembling（ワールド座標の 20 次元で平均）
    → 6D をグラム・シュミットで回転行列に戻して IK（IKController）→ 目標関節角。

運動学と注視座標の計算は、ユーザーが書いた kinematics/・gaze/ を呼ぶだけ（線引き: 腕の姿勢を MuJoCo から読まない）。
"""

import numpy as np
import torch

from pai_act.data.chunk_dataset import ChunkDataset
from pai_act.gaze.frames import gaze_to_world, pose_to_vec, vec_to_pose, world_to_gaze
from pai_act.gaze.lookat import EYE, look_at
from pai_act.kinematics.fk import ee_pose
from pai_act.kinematics.ik import solve_ik

ACTION_SPACES = ("joint", "world", "gaze_a", "gaze_b")
GAZE_SPACES = ("gaze_a", "gaze_b")
ROT_NORMS = ("zscore", "identity")
# 関節角 14 次元の中の位置
ARM_SLICES = {"left": slice(0, 6), "right": slice(7, 13)}
GRIPPER_JOINT_IDX = (6, 13)
# 手先の表し方 20 次元の中の位置
POSE_DIM = 9  # [位置 3; 6D 6]
ARM_DIM = POSE_DIM + 1  # ＋グリッパー
EE_ACTION_DIM = 2 * ARM_DIM
POSE_SLICES = (slice(0, POSE_DIM), slice(ARM_DIM, ARM_DIM + POSE_DIM))
GRIPPER_EE_IDX = (POSE_DIM, ARM_DIM + POSE_DIM)
ROT6D_IDX = np.r_[3:9, ARM_DIM + 3 : ARM_DIM + 9]  # 正規化で 6D だけを扱うときの添字


def check_space(space: str) -> None:
    if space not in ACTION_SPACES:
        raise ValueError(f"unknown action_space: {space}（{' / '.join(ACTION_SPACES)}）")


def action_dim(space: str) -> int:
    check_space(space)
    return 14 if space == "joint" else EE_ACTION_DIM


def joints_to_world(action: np.ndarray) -> np.ndarray:
    """目標関節角 (..., 14) → ワールド座標の手先の表し方 (..., 20)。FK はユーザーの ee_pose。"""
    flat = np.asarray(action, dtype=np.float64).reshape(-1, 14)
    out = np.empty((len(flat), EE_ACTION_DIM))
    for (side, sl), pose_sl, g_ee, g_j in zip(
        ARM_SLICES.items(), POSE_SLICES, GRIPPER_EE_IDX, GRIPPER_JOINT_IDX, strict=True
    ):
        out[:, pose_sl] = pose_to_vec(np.stack([ee_pose(q, side) for q in flat[:, sl]]))
        out[:, g_ee] = flat[:, g_j]
    return out.reshape(*np.shape(action)[:-1], EE_ACTION_DIM)


def gaze_frame_of(space: str, gaze_point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """注視座標の (R, 原点)。R は look_at(EYE, 注視点)、原点は A なら眼・B なら注視点（D1〜D3）。"""
    R = look_at(EYE, gaze_point)
    return R, (EYE if space == "gaze_a" else np.asarray(gaze_point, dtype=np.float64))


def _map_poses(vec: np.ndarray, fn) -> np.ndarray:
    """(..., 20) の左右の姿勢 9 次元に、姿勢 (..., 4, 4) → (..., 4, 4) の変換 fn をかける（グリッパーはそのまま）。"""
    out = np.array(vec, dtype=np.float64)
    for sl in POSE_SLICES:
        out[..., sl] = pose_to_vec(fn(vec_to_pose(out[..., sl])))
    return out


def world_to_space(vec: np.ndarray, space: str, gaze_point: np.ndarray | None) -> np.ndarray:
    """ワールド座標の手先 (..., 20) → space の表し方 (..., 20)。gaze_point はチャンクの開始時刻の注視点 (3,)。"""
    if space == "world":
        return np.asarray(vec, dtype=np.float64)
    assert space in GAZE_SPACES and gaze_point is not None
    R, origin = gaze_frame_of(space, gaze_point)
    return _map_poses(vec, lambda T: world_to_gaze(T, R, origin))


def space_to_world(vec: np.ndarray, space: str, gaze_point: np.ndarray | None) -> np.ndarray:
    """world_to_space の逆。評価で、予測したチャンクを予測した時刻の注視点でワールド座標に戻す（D5）。"""
    if space == "world":
        return np.asarray(vec, dtype=np.float64)
    assert space in GAZE_SPACES and gaze_point is not None
    R, origin = gaze_frame_of(space, gaze_point)
    return _map_poses(vec, lambda T: gaze_to_world(T, R, origin))


class IKController:
    """ワールド座標の手先 (20,) → 目標関節角 (14,)。エピソードごとに reset(観測した関節角) する。

    IK の初期値は前のステップの解（t = 0 は観測した関節角）。4. の実験で、毎回 0 から解くと
    右腕の 1.1% のステップで裏返した解・2π ずれた解になったため。収束しなかったときも最後の値を使い、回数を数える。
    """

    def __init__(self, **ik_kwargs):
        self.ik_kwargs = ik_kwargs
        self.q_prev: dict[str, np.ndarray] = {}
        self.calls = 0
        self.not_converged = 0
        self.iters = 0

    def reset(self, state: np.ndarray) -> None:
        self.q_prev = {s: np.asarray(state[sl], dtype=np.float64) for s, sl in ARM_SLICES.items()}

    def __call__(self, vec: np.ndarray) -> np.ndarray:
        action = np.zeros(14)
        for (side, sl), pose_sl, g_ee, g_j in zip(
            ARM_SLICES.items(), POSE_SLICES, GRIPPER_EE_IDX, GRIPPER_JOINT_IDX, strict=True
        ):
            res = solve_ik(vec_to_pose(vec[pose_sl]), self.q_prev[side], side, **self.ik_kwargs)
            action[sl] = res.q
            action[g_j] = vec[g_ee]
            self.q_prev[side] = res.q
            self.calls += 1
            self.iters += res.iters
            self.not_converged += int(not res.converged)
        return action

    def stats(self) -> dict:
        return {
            "calls": self.calls,
            "not_converged": self.not_converged,
            "mean_iters": self.iters / max(self.calls, 1),
        }


class ActionSpaceChunkDataset(ChunkDataset):
    """ChunkDataset の行動チャンクを、space の表し方（20 次元）に置き換えたもの。

    Args:
        source, episodes, chunk_size: ChunkDataset と同じ。
        space: "world" / "gaze_a" / "gaze_b"。
        world_actions: (N, 20) 全フレームの行動をワールド座標の手先にしたもの（joints_to_world(source.action)）。
        gaze_points: (N, 3) 全フレームの注視点（cube はキューブの中心。exps/gaze_data.py で作る）。world では None でよい。
        views: 入力する画像（ChunkDataset と同じ。None ならデータセットの top）。

    サンプルの "action" は (k, 20) float32。エピソード外のステップは、最後のフレームの行動で埋める（ChunkDataset と同じ）。
    """

    def __init__(
        self,
        source,
        episodes: list[int],
        chunk_size: int,
        space: str,
        world_actions: np.ndarray,
        gaze_points: np.ndarray | None,
        views: list[np.ndarray] | None = None,
    ):
        super().__init__(source, episodes, chunk_size, views)
        assert space in ("world", *GAZE_SPACES)
        assert space == "world" or gaze_points is not None
        self.space = space
        self.world_actions = world_actions
        self.gaze_points = gaze_points

    def chunk(self, index: int) -> np.ndarray:
        """index 番目のサンプルの行動チャンク (k, 20)。時刻 t の注視点の座標系で表す（D5）。"""
        t, end = self.index[index]
        steps = np.minimum(np.arange(t, t + self.chunk_size), end - 1)
        p = None if self.gaze_points is None else self.gaze_points[t]
        return world_to_space(self.world_actions[steps], self.space, p)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = super().__getitem__(index)
        sample["action"] = torch.from_numpy(self.chunk(index).astype(np.float32))
        return sample


def fit_action_norm(policy, dataset: ActionSpaceChunkDataset, rot_norm: str, stride: int = 5):
    """手先の表し方の正規化の統計量を、学習サンプルのチャンク（埋め草を除く）から求めて policy に設定する。

    注視座標では同じフレームの行動でも、どのチャンクに入るか（開始時刻の注視点）で値が変わるので、
    フレームごとの値ではなく、学習に実際に出てくるチャンクから求める（stride サンプルおき）。

    rot_norm:
        zscore   … 全次元を平均・標準偏差で標準化する（第1回・ACT 公式実装と同じ）
        identity … 6D 回転の 12 次元は正規化しない（mean 0・std 1。Diffusion Policy・UMI と同じ）。
                    6D の成分は回転行列の成分で、もともと −1〜1 に収まるため
    """
    if rot_norm not in ROT_NORMS:
        raise ValueError(f"unknown rot_norm: {rot_norm}（{' / '.join(ROT_NORMS)}）")
    vecs = []
    for i in range(0, len(dataset), stride):
        t, end = dataset.index[i]
        vecs.append(dataset.chunk(i)[: end - t])  # エピソード内のステップだけ
    x = np.concatenate(vecs)
    policy.action_norm.fit(x)
    if rot_norm == "identity":
        policy.action_norm.mean[ROT6D_IDX] = 0.0
        policy.action_norm.std[ROT6D_IDX] = 1.0
