"""デモの行動をシミュレータで開ループ再生し、データとシミュレータの対応を検証する。

確認したいこと:
- データセットの action をそのまま env.step() に渡してよいか（行動空間の一致）
- 再生したときにシミュレータの関節状態がデータの observation.state を追従するか
- 成功判定（reward == 4）がどう出るか

「開ループ」とは、観測を見ずに、記録された行動列を先頭から順に流し込むこと。
シミュレータとデータが一致していれば、デモと同じ初期配置から同じ行動を流せば同じ結果（成功）になるはず。
これが成り立たないと、学習したポリシーがいくら正確でも成功しないので、学習より先に確認しておく。

キューブの初期位置はデータセットに記録されていないため、
初期フレームに写っている赤いキューブの画素重心からテーブル上の (x, y) を推定してシミュレータに置く:
    1. calibrate: シミュレータでキューブを格子点に置いて描画し、「画素重心 (u, v) → 位置 (x, y)」の対応を集め、
       2次多項式を最小二乗法で当てはめる
    2. デモの初期フレームの画素重心を 1 の多項式に入れて (x, y) を推定する

--fk-ik（第2回の段階 1 の完了条件）:
    行動（目標関節角）を自作の FK で手先の姿勢にし、自作の IK で関節角に戻してから再生する。
    行動を手先の姿勢で表しても、関節角に戻したときにタスクが成り立つか（特異点・可動範囲・解の選び方で
    壊れないか）を、学習の前に確かめる。再生は開ループなので、再生の前にエピソード全体を変換しておく。
    IK の初期値は、評価と同じ条件にするため、t = 0 はデモの初期状態 state[0]、それ以降は前のステップの IK の解。
    デモの行動そのものを初期値にすると、答えから解き始めることになり確かめにならない。
    グリッパー（インデックス 6, 13）は関節角のまま使う（手先の姿勢に含まれないため）。

使い方（リポジトリ直下で実行）:
    bash scripts/replay_demo.sh                                   # 全50本を再生して検証
    bash scripts/replay_demo.sh --episodes 0 1 2 --video-episodes 0 # 一部だけ再生し、動画も保存
    bash scripts/replay_demo.sh --fk-ik                           # 行動を FK → IK で往復させて再生
出力: outputs/replay/replay_epXX.mp4（左: シミュレータでの再生 / 右: デモの動画）
      --fk-ik のときは outputs/replay_fk_ik/ に動画と、ステップごとの誤差 fk_ik_stats.npz
"""

import argparse
from pathlib import Path

import imageio
import numpy as np

from pai_act.data.dataset import AlohaDataset
from pai_act.exps.sim import make_env, reset_with_box_pose
from pai_act.kinematics.fk import ee_pose
from pai_act.kinematics.ik import pose_error, solve_ik

CUBE_Z = 0.05  # キューブの高さ（gym-aloha のサンプリングでも固定値）
CUBE_QUAT = [1.0, 0.0, 0.0, 0.0]  # 回転なし（gym-aloha も回転させない）
# 14 次元の行動・状態のうち、各腕の 6 関節のインデックス（[6]・[13] はグリッパー）
ARM_SLICES = {"left": slice(0, 6), "right": slice(7, 13)}


def red_centroid(image: np.ndarray) -> np.ndarray:
    """画像 (H, W, 3) の中の赤いキューブの画素重心 [u, v]（u: 横方向の列, v: 縦方向の行）を返す。"""
    im = image.astype(np.int16)  # uint8 のままだと 2 * g が 255 を超えたときにあふれる
    # 影の中ではキューブの赤が暗くなるので、明るさではなく色の比率で判定する
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mask = (r > 40) & (r > 2 * g) & (r > 2 * b)
    ys, xs = np.nonzero(mask)
    assert len(xs) > 0, "赤いキューブが画像に見つからない"
    return np.array([xs.mean(), ys.mean()])


def poly_features(uv: np.ndarray) -> np.ndarray:
    """画素座標 (N, 2) を2次多項式の特徴 [1, u, v, u², uv, v²] (N, 6) に変換する。

    カメラは斜め上からテーブルを見ているので、画素座標とテーブル上の位置の関係は線形ではない
    （遠くほど小さく写る）。2次の項を入れてその歪みを近似する。
    u, v は画像サイズで割って 0〜1 程度にし、最小二乗の数値的な安定性を保つ。
    """
    u, v = uv[:, 0] / 640, uv[:, 1] / 480
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)


def calibrate(env, n: int = 7) -> np.ndarray:
    """キューブをテーブル上の格子点に置いて描画し、画素重心 → (x, y) の2次多項式を最小二乗で当てる。

    Returns:
        係数行列 coef (6, 2)。poly_features(uv) @ coef で (x, y) が得られる。
    """
    # gym-aloha のサンプリング範囲（x∈[0, 0.2], y∈[0.4, 0.6]）を覆う
    xs, ys = np.meshgrid(np.linspace(0.0, 0.2, n), np.linspace(0.4, 0.6, n))
    xy = np.stack([xs.ravel(), ys.ravel()], axis=1)
    uv = np.array(
        [
            red_centroid(reset_with_box_pose(env, [x, y, CUBE_Z, *CUBE_QUAT])["pixels"]["top"])
            for x, y in xy
        ]
    )
    coef, *_ = np.linalg.lstsq(poly_features(uv), xy, rcond=None)
    err = np.abs(poly_features(uv) @ coef - xy).max()
    print(f"calibration: max fit error {err * 1000:.2f} mm over {len(xy)} points")
    return coef


def fk_ik_roundtrip(action: np.ndarray, state0: np.ndarray, **ik_kwargs) -> tuple[np.ndarray, dict]:
    """行動の腕の関節角を FK → IK で往復させる。

    Args:
        action: (T, 14) デモの行動（目標関節角）。
        state0: (14,) デモの初期状態。IK の t = 0 の初期値に使う。
        ik_kwargs: solve_ik に渡す許容値など（tol_pos・tol_rot・max_iters）。省略時は solve_ik の既定値。

    Returns:
        action_ik: (T, 14) 腕の 12 関節を IK の解に置き換えた行動（グリッパーはデモのまま）。
        stats: ステップごとの値。2 列目の軸は (左, 右)。
            pos_err: (T, 2) 手先の位置の誤差 [m]（デモの行動の FK と、IK の解の FK の差）
            rot_err: (T, 2) 手先の回転の誤差 [rad]
            joint_diff: (T, 2) IK の解とデモの行動の、6 関節の差の絶対値の最大 [rad]
            iters: (T, 2) IK の更新の回数
            converged: (T, 2) IK が許容値の中に収束したか
    """
    T = len(action)
    action_ik = action.astype(np.float64).copy()
    stats = {
        k: np.zeros((T, 2), dtype=bool if k == "converged" else np.float64)
        for k in ("pos_err", "rot_err", "joint_diff", "iters", "converged")
    }
    for j, (side, sl) in enumerate(ARM_SLICES.items()):
        q_prev = state0[sl].astype(np.float64)  # 評価と同じく、観測できる初期状態から解き始める
        for t in range(T):
            q_demo = action[t, sl].astype(np.float64)
            T_target = ee_pose(q_demo, side)  # (4, 4) デモの行動が表す手先の姿勢
            res = solve_ik(T_target, q_prev, side, **ik_kwargs)
            # 誤差は IK の戻り値ではなく、解の FK から測り直す（収束しなかったときも同じ定義で比べる）
            e = pose_error(T_target, ee_pose(res.q, side))  # (6,)
            stats["pos_err"][t, j] = np.linalg.norm(e[:3])
            stats["rot_err"][t, j] = np.linalg.norm(e[3:])
            stats["joint_diff"][t, j] = np.abs(res.q - q_demo).max()
            stats["iters"][t, j] = res.iters
            stats["converged"][t, j] = res.converged
            action_ik[t, sl] = res.q
            q_prev = res.q
    return action_ik, stats


def replay(env, episode, box_pose, action: np.ndarray | None = None) -> dict:
    """キューブを box_pose に置いてリセットし、デモの行動を先頭から順に実行する。

    action を渡すと、デモの行動の代わりにそれを流す（--fk-ik で、IK で戻した行動を流すため）。

    Returns:
        frames: シミュレータのカメラ画像 (T, H, W, 3)。デモの images と同じ時刻に揃えてある
        state_err: 次元ごとの関節角の平均絶対誤差 (14,)（シミュレータの状態 vs デモの state）
        max_reward / success / first_success_step: 報酬の最大値・成功したか・初めて成功したステップ
    """
    obs = reset_with_box_pose(env, box_pose)
    frames, states, rewards = [obs["pixels"]["top"]], [obs["agent_pos"]], []
    for a in episode.action if action is None else action:
        obs, reward, _, _, _ = env.step(a.astype(np.float64))
        frames.append(obs["pixels"]["top"])
        states.append(obs["agent_pos"])
        rewards.append(reward)
    states = np.array(states[:-1])  # states[t] は action[t] を実行する前の状態
    return {
        "frames": np.array(frames[:-1]),
        "state_err": np.abs(states - episode.state).mean(axis=0),
        "max_reward": max(rewards),
        "success": 4 in rewards,
        "first_success_step": rewards.index(4) if 4 in rewards else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes", type=int, nargs="*", default=None, help="省略時は全エピソード"
    )
    parser.add_argument("--video-episodes", type=int, nargs="*", default=[0], help="動画を保存する")
    parser.add_argument("--out-dir", type=Path, default=None, help="省略時は outputs/replay")
    parser.add_argument("--fk-ik", action="store_true", help="行動を FK → IK で往復させて再生する")
    parser.add_argument(
        "--joint-diff-thresh",
        type=float,
        default=0.01,
        help="--fk-ik で、IK の解がデモの行動と「違う値」とみなす関節角の差 [rad]",
    )
    # IK の許容値。省略時は solve_ik の既定値（0.1 mm・1e-3 rad・100 回）。
    # 既定値で打ち切ったときに残る誤差だけで、受け渡しの成否が変わる回があったので、変えて比べられるようにする
    parser.add_argument("--ik-tol-pos", type=float, default=None, help="IK の位置の許容値 [m]")
    parser.add_argument("--ik-tol-rot", type=float, default=None, help="IK の回転の許容値 [rad]")
    parser.add_argument("--ik-max-iters", type=int, default=None, help="IK の更新の回数の上限")
    args = parser.parse_args()
    ik_kwargs = {
        k: v
        for k, v in (
            ("tol_pos", args.ik_tol_pos),
            ("tol_rot", args.ik_tol_rot),
            ("max_iters", args.ik_max_iters),
        )
        if v is not None
    }
    if args.out_dir is None:
        args.out_dir = Path("outputs/replay_fk_ik" if args.fk_ik else "outputs/replay")

    ds = AlohaDataset()
    # 成功判定で打ち切られずに全行動を流せるよう、ステップ上限はデモの長さより長くしておく
    env = make_env(max_episode_steps=len(ds[0].action) + 1)
    coef = calibrate(env)
    episodes = args.episodes if args.episodes is not None else range(len(ds))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    all_stats: dict[str, np.ndarray] = {}  # --fk-ik のときの、エピソードごとのステップの値
    for i in episodes:
        ep = ds[i]
        uv = red_centroid(np.asarray(ep.images[0]))
        x, y = (poly_features(uv[None]) @ coef)[0]
        action = None
        if args.fk_ik:
            action, st = fk_ik_roundtrip(ep.action, ep.state[0], **ik_kwargs)
            for k, v in st.items():
                all_stats[f"ep{i:02d}_{k}"] = v
            print(
                f"ep {i:2d} fk-ik: pos_err median={np.median(st['pos_err']) * 1000:.3f}mm "
                f"max={st['pos_err'].max() * 1000:.3f}mm "
                f"rot_err median={np.median(st['rot_err']):.2e}rad max={st['rot_err'].max():.2e}rad "
                f"joint_diff max={st['joint_diff'].max():.3f}rad "
                f"(>{args.joint_diff_thresh}rad: "
                f"{(st['joint_diff'] > args.joint_diff_thresh).any(axis=1).mean():.1%} of steps) "
                f"iters mean={st['iters'].mean():.2f} converged={st['converged'].mean():.1%}"
            )
        r = replay(env, ep, [x, y, CUBE_Z, *CUBE_QUAT], action)
        # 推定したキューブ位置がデータの初期フレームと合っているか（画素重心のずれ）
        pix_err = np.linalg.norm(red_centroid(r["frames"][0]) - uv)
        results.append(r["success"])
        # arm_err: 腕の12関節の誤差 [rad] / grip_err: グリッパー2つ（インデックス 6, 13）の誤差
        print(
            f"ep {i:2d}: cube=({x:.3f}, {y:.3f}) pix_err={pix_err:.1f}px "
            f"max_reward={r['max_reward']} success={r['success']} "
            f"(step {r['first_success_step']}) "
            f"arm_err={r['state_err'][[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].mean():.4f}rad "
            f"grip_err={r['state_err'][[6, 13]].mean():.4f}"
        )
        if i in args.video_episodes:
            # 横方向（axis=2 は幅）に並べて、シミュレータとデモを同時に見比べられる動画にする
            side_by_side = np.concatenate([r["frames"], np.asarray(ep.images)], axis=2)
            path = args.out_dir / f"replay_ep{i:02d}.mp4"
            imageio.mimsave(path, list(side_by_side), fps=ds.fps)
            print(f"  saved {path} (左: シミュレータでの再生 / 右: デモ動画)")

    print(f"success: {sum(results)}/{len(results)} = {np.mean(results):.1%}")

    if args.fk_ik:
        # 全エピソード・両腕のステップをまとめた要約（GAZE_IMPLEMENTATION.md の 5. の表の値）
        def cat(k: str) -> np.ndarray:
            return np.concatenate([v for name, v in all_stats.items() if name.endswith(f"_{k}")])

        pos, rot, jd = cat("pos_err"), cat("rot_err"), cat("joint_diff")
        print(
            f"fk-ik overall: pos_err median={np.median(pos) * 1000:.3f}mm max={pos.max() * 1000:.3f}mm "
            f"rot_err median={np.median(rot):.2e}rad max={rot.max():.2e}rad"
        )
        for j, side in enumerate(ARM_SLICES):
            print(
                f"  {side:5s}: joint_diff max={jd[:, j].max():.3f}rad "
                f">{args.joint_diff_thresh}rad in {(jd[:, j] > args.joint_diff_thresh).mean():.2%} "
                f"of steps, converged={cat('converged')[:, j].mean():.2%}, "
                f"iters mean={cat('iters')[:, j].mean():.2f}"
            )
        all_stats["success"] = np.array(results)
        all_stats["episodes"] = np.array(list(episodes))
        path = args.out_dir / "fk_ik_stats.npz"
        # allow_pickle を明示しないと、ty が **all_stats の値を allow_pickle に渡ると誤検知する
        np.savez(path, allow_pickle=False, **all_stats)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
