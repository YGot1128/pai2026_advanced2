"""第2回: カメラ構成の切り替え（どの画像を、どの画角・大きさで入力するか）。

描画そのもの（MuJoCo を触る部分）は、借用を 1 ファイルに閉じ込めるため exps/sim.py の Renderer に置く。
学習データの再描画（exps/gaze_data.py）と評価（exps/evaluate.py）が同じ Renderer とここの定義を使うことで、
学習と評価で画像の作り方が食い違わないようにする（カメラの姿勢・画角・画像の大きさ）。

    cameras（設定）  入力する画像（views）                       画像の大きさ
    top              データセットの top（第1回と同じ）            480×640
    top_render       デモを再生して描画し直した top               480×640
    top224           描画し直した top（画素数を揃えた対照）       224×224
    gaze             注視 78° ＋ 注視 20°（注視点を見る）          224×224 × 2
    fixed            固定 78° ＋ 固定 20°（向きは固定、眼は同じ）   224×224 × 2

注視カメラ（PLAN の D1・D2）: 眼 EYE（angle カメラの位置）から、その時刻のオラクルの注視点を look-at で見る。
回転はユーザーの gaze/lookat.py（look_at → to_mujoco_camera）で作り、MuJoCo の四元数にする部分だけを sim.py で行う。
固定のカメラ: 眼は注視カメラと同じで、向きは「全デモの全フレームの注視の方向の平均」に固定する
（PLAN 11. の既定。fixed_target で求め、データセットのキャッシュに保存して学習と評価で同じ値を使う）。

描画には、gym-aloha のシーンで使っていないカメラ front_close を、ワールドに固定したうえで姿勢を毎回書き換えて使う
（事前検証 notebooks/feasibility/collect.py と同じやり方。78° と 20° は同じカメラの画角を変えて 2 回描画する）。
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pai_act.gaze.lookat import EYE

GAZE_SIZE = (224, 224)  # 注視・固定のカメラの画像 (H, W)。事前検証と同じ（12/18 にユーザーが決定）
TOP_SIZE = (480, 640)  # データセットの top と同じ


@dataclass(frozen=True)
class View:
    """1 枚の画像の作り方。

    aim: "top"（シーンの top カメラ）/ "gaze"（注視点を見る）/ "fixed"（固定の方向を見る）
    fovy: 縦の画角 [deg]（aim が top のときはシーンの値 78° のまま）
    """

    aim: str
    fovy: float
    size: tuple[int, int]


VIEWS = {
    "top_render": View("top", 78.0, TOP_SIZE),
    # 段階 3 の対照: 1 枚の画素数を gaze78・fixed78 に揃えた top。縦の画角は同じ 78° で、正方形になるぶん左右が狭くなる
    # （横 94° → 78°。机と両手の先は入る）。480×640 を縮めるのではなく、注視カメラと同じく 224×224 で直接描画する
    "top224": View("top", 78.0, GAZE_SIZE),
    "gaze78": View("gaze", 78.0, GAZE_SIZE),
    "gaze20": View("gaze", 20.0, GAZE_SIZE),
    "fixed78": View("fixed", 78.0, GAZE_SIZE),
    "fixed20": View("fixed", 20.0, GAZE_SIZE),
}
# 設定の cameras → 入力する画像の並び（ポリシーには image (N, 3, H, W) としてこの順に渡す。N = 1 なら (3, H, W)）
CAMERA_SETS = {
    "top": ("top",),  # データセットの画像（描画しない）
    "top_render": ("top_render",),
    "top224": ("top224",),
    "gaze": ("gaze78", "gaze20"),
    "fixed": ("fixed78", "fixed20"),
}


def check_cameras(cameras: str) -> tuple[str, ...]:
    if cameras not in CAMERA_SETS:
        raise ValueError(f"unknown cameras: {cameras}（{' / '.join(CAMERA_SETS)}）")
    return CAMERA_SETS[cameras]


def needs_render(cameras: str) -> bool:
    return check_cameras(cameras) != ("top",)


def needs_gaze(views: tuple[str, ...]) -> bool:
    return any(VIEWS[v].aim == "gaze" for v in views if v in VIEWS)


def needs_fixed_target(views: tuple[str, ...]) -> bool:
    return any(VIEWS[v].aim == "fixed" for v in views if v in VIEWS)


def fixed_target(gaze_points: np.ndarray) -> np.ndarray:
    """固定のカメラが見る点 (3,)。眼から各フレームの注視点への単位ベクトルを平均した方向の、眼から 1 m 先の点。

    look-at では方向だけが効くので、距離は何でもよい（1 m にしておく）。
    """
    d = np.asarray(gaze_points, dtype=np.float64) - EYE
    mean_dir = (d / np.linalg.norm(d, axis=1, keepdims=True)).mean(axis=0)
    return EYE + mean_dir / np.linalg.norm(mean_dir)


def fixed_target_path(root: Path) -> Path:
    return root / "cache" / "render" / "fixed_target.json"


def load_fixed_target(root: Path) -> np.ndarray:
    path = fixed_target_path(root)
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に exps/gaze_data.py で注視点を記録する")
    return np.array(json.loads(path.read_text())["target"], dtype=np.float64)
