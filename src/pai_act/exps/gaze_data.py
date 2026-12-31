"""第2回: デモを再生し、毎フレームのオラクルの注視点を記録して、注視カメラなどの画像を描画し直す。

データセットには物体の位置が記録されていないので、初期配置を復元してデモを開ループ再生し、各フレームの観測の時刻
（action[t] を実行する前）の注視点を読み、同じ時刻の画像を exps/sim.py の Renderer で描画する。
    transfer_cube: exps/replay_demo.py と同じ方法（初期フレームの赤い画素からキューブの位置を推定して置く）。
                   再生は 50/50 成功する（第1回）ので、再生のキューブの動きはデモの画像と合っている。
    insertion: デモ i の初期配置は評価シード INSERTION_DEMO_SEEDS[i] の配置と同じ（docs/FEASIBILITY_INSERTION.md）。
               そのまま再生すると 17/50 しか成功しないので、事前検証で見つけた ±2 mm のずらし（INSERTION_SHIFT_DRAW）で
               17 本を足し、34/50 本が成功する。残りの 16 本も、PLAN 11. の既定どおりそのまま使う
               （再生の画像とデモの行動が最後の差し込みで食い違う。I1 と I0 の差で影響を見る）。
学習中に描画すると遅いので、ここで先に描画して保存しておく（PLAN の 7.）。評価では同じ Renderer で毎ステップ描画する。

出力（data/<データセット>/cache/ の下。N はデータセット全体のフレーム数で、行 i は AlohaDataset の state[i]・action[i] と同じフレーム）:
    gaze_point.npy              … (N, 3) float64 注視点（ワールド座標、m）
    render/fixed_target.json    … 固定のカメラが見る点（全フレームの注視点から求める。exps/cameras.py の fixed_target）
    render/<view>.npy（＋.done）… (N, H, W, 3) uint8 描画し直した画像（view は exps/cameras.py の VIEWS のキー）
読み込み: load_gaze_points(source)・load_views(source, views)。

使い方（リポジトリ直下で）:
    uv run python -m pai_act.exps.gaze_data                                   # 注視点だけ（50 本で数分）
    uv run python -m pai_act.exps.gaze_data --views gaze78 gaze20 fixed78 fixed20   # 画像も描画する
    uv run python -m pai_act.exps.gaze_data --views gaze78 --episodes 0 1     # 動作確認（保存しない）
    uv run python -m pai_act.exps.gaze_data --task insertion --views top_render gaze78 gaze20 fixed78 fixed20
固定のカメラ（fixed*）は全フレームの注視点から向きを決めるので、注視点を記録したあとに描画する
（注視点がまだなければ、先に注視点だけを記録してから描画する）。
"""

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pai_act.data.dataset import DATA_ROOT, AlohaDataset
from pai_act.exps.cameras import (
    VIEWS,
    fixed_target,
    fixed_target_path,
    load_fixed_target,
    needs_fixed_target,
)
from pai_act.exps.replay_demo import CUBE_QUAT, CUBE_Z, calibrate, poly_features, red_centroid
from pai_act.exps.sim import Renderer, gaze_point, insertion_pose, make_env, reset_with_box_pose

REPOS = {
    "transfer_cube": "lerobot/aloha_sim_transfer_cube_human",
    "insertion": "lerobot/aloha_sim_insertion_human",
}

# insertion のデモ i の初期配置 = 評価シード INSERTION_DEMO_SEEDS[i] の配置（12/4 の事前検証で、初期フレームの
# 赤・青の画素重心をシード 0〜199 と照合して 1 対 1 に決まった。照合の結果は、シード番号を文字列として並べた順と一致した）
INSERTION_DEMO_SEEDS = sorted(range(50), key=str)
# 再生が失敗するデモのうち、初期配置をずらすと成功するもの: デモ番号 → ずらし方の番号 k
# （12/4 の事前検証 notebooks/feasibility/insertion_pose_search.py で見つけた値。探索は np.random.default_rng(0) から
# ±2 mm の一様乱数を順に引いて試していたので、その k 番目（0 始まり）の値が成功したずらし方。ログには 0.01 mm に丸めた値しか
# 残っておらず、丸めた値で再生すると 4 本が失敗に変わった（12/19。差し込みは µm の差でも成否が変わる）ので、乱数を引き直して使う）
INSERTION_SHIFT_DRAW = {
    0: 6,
    3: 4,
    7: 4,
    8: 8,
    9: 6,
    10: 16,
    11: 9,
    12: 9,
    14: 22,
    23: 33,
    25: 41,
    29: 56,
    36: 62,
    43: 74,
    45: 63,
    46: 77,
    47: 93,
}


def insertion_shift_mm(k: int) -> np.ndarray:
    """ずらし方の番号 k → [ペグ x, ペグ y, ソケット x, ソケット y] のずらし [mm]（事前検証の探索と同じ乱数列）。"""
    rng = np.random.default_rng(0)
    for _ in range(k):
        rng.uniform(-2e-3, 2e-3, size=4)
    return rng.uniform(-2e-3, 2e-3, size=4) * 1000


def dataset_root(task: str) -> Path:
    """タスクのデータセットの置き場所（AlohaDataset.root と同じ）。評価で固定のカメラの向きを読むのに使う。"""
    return DATA_ROOT / REPOS[task].split("/")[-1]


def cache_path(source: AlohaDataset):
    return source.root / "cache" / "gaze_point.npy"


def view_path(source: AlohaDataset, view: str):
    return source.root / "cache" / "render" / f"{view}.npy"


def load_gaze_points(source: AlohaDataset) -> np.ndarray:
    path = cache_path(source)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} がない。先に uv run python -m pai_act.exps.gaze_data で作る"
        )
    points = np.load(path)
    assert points.shape == (len(source.state), 3), points.shape
    return points


def load_views(source: AlohaDataset, views: tuple[str, ...]) -> list[np.ndarray]:
    """描画し直した画像の memmap を views の順に返す。各 (N, H, W, 3) uint8。"""
    out = []
    for v in views:
        path = view_path(source, v)
        if not path.with_suffix(".done").exists():
            raise FileNotFoundError(
                f"{path} がない（または描画の途中）。先に "
                f"uv run python -m pai_act.exps.gaze_data --views {v} で描画する"
            )
        arr = np.load(path, mmap_mode="r")
        assert arr.shape[0] == len(source.state), arr.shape
        out.append(arr)
    return out


def save_fixed_target(source: AlohaDataset, points: np.ndarray) -> None:
    """固定のカメラが見る点を、全フレームの注視点から求めて保存する（学習と評価で同じ値を使うため）。"""
    target = fixed_target(points)
    path = fixed_target_path(source.root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"target": target.tolist(), "note": "exps/cameras.py fixed_target"}))
    print(f"saved -> {path}（固定のカメラが見る点 {np.round(target, 3).tolist()}）")


def initial_pose(task: str, episode: int, first_image: np.ndarray, coef) -> np.ndarray:
    """デモ episode を再生するときの物体の初期姿勢（reset_with_box_pose に渡す形）。"""
    if task == "transfer_cube":
        x, y = (poly_features(red_centroid(first_image)[None]) @ coef)[0]
        return np.array([x, y, CUBE_Z, *CUBE_QUAT], dtype=np.float64)
    pose = insertion_pose(INSERTION_DEMO_SEEDS[episode])
    if episode in INSERTION_SHIFT_DRAW:
        pose[[0, 1, 7, 8]] += insertion_shift_mm(INSERTION_SHIFT_DRAW[episode]) / 1000
    return pose


def replay(
    task: str = "transfer_cube",
    views: tuple[str, ...] = (),
    episodes: list[int] | None = None,
) -> None:
    """デモを再生して注視点を記録し、views の画像を描画する。

    episodes を指定したときは動作確認とみなし、何も保存しない（成功したかと注視点の一致だけを表示する）。
    """
    ds = AlohaDataset(REPOS[task])
    save = episodes is None
    eps = list(range(len(ds))) if episodes is None else episodes
    old_points = load_gaze_points(ds) if cache_path(ds).exists() else None
    fixed = None
    if needs_fixed_target(views):
        if old_points is None:
            print("固定のカメラの向きを決めるため、先に注視点だけを記録する")
            replay(task)
            old_points = load_gaze_points(ds)
        if not fixed_target_path(ds.root).exists():
            save_fixed_target(ds, old_points)
        fixed = load_fixed_target(ds.root)

    env = make_env(task, max_episode_steps=max(e - s for s, e in ds.ranges) + 1)
    renderer = Renderer(env, fixed)
    coef = calibrate(env) if task == "transfer_cube" else None
    points = np.zeros((len(ds.state), 3))
    outs = {}
    if save:
        for v in views:
            h, w = VIEWS[v].size
            path = view_path(ds, v)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".done").unlink(missing_ok=True)
            outs[v] = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.uint8, shape=(len(ds.state), h, w, 3)
            )

    successes = {}
    for i in tqdm(eps, desc="replay"):
        ep = ds[i]
        start, _ = ds.ranges[i]
        reset_with_box_pose(env, initial_pose(task, i, np.asarray(ep.images[0]), coef))
        rewards = []
        for t, a in enumerate(ep.action):
            p = gaze_point(env, task)
            points[start + t] = p
            for v in views:
                im = renderer.render(v, p)
                if save:
                    outs[v][start + t] = im
            _, reward, _, _, _ = env.step(a.astype(np.float64))
            rewards.append(reward)
        successes[i] = 4 in rewards
    env.close()

    n_ok = sum(successes.values())
    print(f"replay success {n_ok}/{len(eps)}")
    failed = [i for i, s in successes.items() if not s]
    if failed:
        print(f"再生が失敗したエピソード（注視点・画像がデモと合わない可能性）: {failed}")
    if old_points is not None:
        frames = np.concatenate([np.arange(*ds.ranges[i]) for i in eps])
        diff = np.abs(points[frames] - old_points[frames]).max()
        print(f"記録済みの注視点との差の最大: {diff * 1000:.4f} mm（再生は決定的なので 0 のはず）")
    if not save:
        return

    path = cache_path(ds)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, points)
    print(f"saved -> {path}")
    save_fixed_target(ds, points)
    for v, out in outs.items():
        out.flush()
        view_path(ds, v).with_suffix(".done").touch()
        print(f"saved -> {view_path(ds, v)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="transfer_cube", choices=list(REPOS))
    parser.add_argument("--views", nargs="*", default=[], choices=list(VIEWS))
    parser.add_argument("--episodes", nargs="*", type=int, default=None)
    args = parser.parse_args()
    replay(args.task, tuple(args.views), args.episodes)
