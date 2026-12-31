"""評価ハーネス: シミュレータ上でのロールアウト、成功率の算出、動画保存（全ポリシーで共通）。

使い方（リポジトリ直下で実行）:
    bash scripts/evaluate.sh                                         # runs/baseline/ckpt_last.pt を評価
    bash scripts/evaluate.sh --ckpt runs/xxx/ckpt_last.pt --num-episodes 10 --no-temporal-ensemble
    uv run python -m pai_act.exps.evaluate --help                    # 設定項目の一覧と既定値
出力は既定で runs/<name>/eval_<ckpt名>/ に保存される（results.json と videos/*.mp4）。
results.json の各項目・報酬・失敗の型の定義は docs/EVALUATION.md にまとめてある。

ロールアウト（rollout）とは、学習済みポリシーを閉ループで動かすこと:
    観測 → ポリシーが行動チャンクを予測 → ChunkExecutor が今の行動を選ぶ → シミュレータを1ステップ進める → 観測 → ...
学習時は常に「デモの正しい観測」を入力にしていたが、ロールアウトでは自分の行動の結果が次の入力になる。
小さな誤差で軌道がデモから外れると、見たことのない観測に対して行動することになり、誤差が積み重なる。
そのため、学習の損失だけでなく、この閉ループでの成功率で性能を測る。

transfer cube の報酬（gym-aloha の定義。毎ステップその瞬間の接触から決まり、下の条件のうち満たす最も大きい値になる。
エピソード中の最大値で「どこまで進んだか」が分かる）:
    0: 右グリッパーの指がキューブに触れていない
    1: 右グリッパーの指がキューブに触れている
    2: 右グリッパーの指が触れていて、キューブがテーブルに触れていない（持ち上げた）
    3: 左グリッパーの指がキューブに触れている（受け渡しを試みた）
    4: 左グリッパーの指が触れていて、キューブがテーブルに触れていない = 成功（ここでエピソードを終了する）

評価条件: エピソード i はシード seed+i でリセットする（キューブの初期位置がシードで決まる）。
同じシード列を使えば、異なるポリシーを同じ初期配置の集合で比較できる。
"""

import json
import time
from functools import partial
from pathlib import Path

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from pai_act.exps.action_space import GAZE_SPACES, IKController, space_to_world
from pai_act.exps.cameras import (
    check_cameras,
    load_fixed_target,
    needs_fixed_target,
    needs_gaze,
    needs_render,
)
from pai_act.exps.checkpoint import load_checkpoint
from pai_act.exps.config import EvalConfig, parse_config
from pai_act.exps.gaze_data import dataset_root
from pai_act.exps.inference import ChunkExecutor
from pai_act.exps.sim import PhysicsError, Renderer, gaze_point, make_env
from pai_act.policies.base import Policy

SUCCESS_REWARD = 4
# 報酬の段階の呼び名と、失敗したエピソードの型（最大報酬 r の次の段階 r+1 に進めなかった、という意味で名付ける）。タスクごと
TASK_LABELS = {
    "transfer_cube": (
        ["none", "touched", "lifted", "transfer attempted", "success"],
        ["no_touch", "not_lifted", "not_transferred", "transfer_failed"],
    ),
    # 第2回: insertion の報酬（gym-aloha の定義）。1: 左がソケット・右がペグに触れた / 2: 両方を持ち上げた
    # （どちらも机に触れていない）/ 3: ペグがソケットに触れた / 4: ペグがソケットの中のピンに触れた = 差し込めた
    "insertion": (
        ["none", "touched both", "lifted both", "peg touches socket", "success"],
        ["no_touch", "not_lifted", "not_contacted", "not_inserted"],
    ),
}
# transfer cube の呼び名（visualize/compare.py などが使う）
REWARD_LABELS, FAILURE_TYPES = TASK_LABELS["transfer_cube"]
# diffusion / flow_matching の推論の設定。評価時に上書きでき、results.json に実際に使った値を残す
# （ポリシーが持っているものだけ。diffusion は sampler / x0_clip、flow_matching は solver を持つ）
SAMPLER_OPTIONS = ("sampler", "solver", "num_inference_steps", "x0_clip", "ddim_eta")


def to_image_tensor(images: list[np.ndarray]) -> torch.Tensor:
    """画像 (H, W, 3) のリスト → 学習バッチの 1 サンプルと同じ形（data/chunk_dataset.py）。

    1 枚なら (3, H, W)、2 枚以上なら (V, 3, H, W)。
    """
    t = [torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1) for im in images]
    return t[0] if len(t) == 1 else torch.stack(t)


@torch.no_grad()
def predict(
    policy: Policy,
    obs: dict,
    device: torch.device,
    timings: list[float] | None = None,
    images: list[np.ndarray] | None = None,
) -> np.ndarray:
    """gym-aloha の観測1つからチャンク (k, 14) を予測する。

    シミュレータの観測を、学習バッチと同じ形・型（バッチ次元1、画像は (3, H, W) uint8、状態は float32）に揃えて渡す。
    images: 第2回: 描画し直した画像のリスト（exps/sim.py の Renderer）。None なら観測の top を使う。
    timings を渡すと、predict_chunk 1回にかかった秒数を追記する（制御周期 50Hz = 20ms に収まるかを見るため）。
    """
    if images is None:
        images = [obs["pixels"]["top"]]
    image = to_image_tensor(images)[None].to(device)
    state = torch.from_numpy(obs["agent_pos"]).float()[None].to(device)
    start = time.perf_counter()
    chunk = policy.predict_chunk({"image": image, "state": state})
    if timings is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)  # GPU の計算は非同期なので、終わるのを待ってから測る
        timings.append(time.perf_counter() - start)
    return chunk[0].float().cpu().numpy()


def compose(top: np.ndarray, images: list[np.ndarray] | None) -> np.ndarray:
    """動画の 1 フレーム: top (480, 640) の右に、描画した画像を縦に並べた列を付ける（top だけなら top のまま）。

    注視カメラの映像をレポートの動画で top と見比べられるように。各画像は高さ 480 / 枚数 の正方形に縮める。
    """
    if not images:
        return top
    h = top.shape[0] // len(images)
    col = np.concatenate([np.asarray(Image.fromarray(im).resize((h, h))) for im in images])
    pad = top.shape[0] - col.shape[0]
    if pad:
        col = np.pad(col, ((0, pad), (0, 0), (0, 0)))
    return np.concatenate([top, col], axis=1)


def annotate(frame: np.ndarray, text: str) -> np.ndarray:
    """動画のフレーム左上に文字を書き込む（どのエピソードの何ステップ目かを動画で分かるように）。"""
    im = Image.fromarray(frame)
    ImageDraw.Draw(im).text(
        (8, 8), text, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0)
    )
    return np.asarray(im)


def rollout(
    env,
    policy: Policy,
    executor: ChunkExecutor,
    seed: int,
    device: torch.device,
    record: bool,
    timings: list[float] | None = None,
    space: str = "joint",
    task: str = "transfer_cube",
    ik: IKController | None = None,
    renderer: Renderer | None = None,
    views: tuple[str, ...] = (),
) -> dict:
    """1エピソードを実行する。

    第2回: space が joint 以外のときは、予測したチャンクを予測した時刻の注視点でワールド座標に戻してから
    executor に渡し（D5。temporal ensembling はワールド座標の 20 次元で平均する）、選んだ行動を IK で関節角にする。
    renderer を渡したときは、毎ステップ views の画像を描画してポリシーの入力にする（学習データの再描画と同じ Renderer）。

    Returns:
        success: 成功したか / max_reward: エピソード中の最大報酬（0〜4）/ steps: 実行したステップ数
        frames: record=True のとき、各ステップのカメラ画像 (H, W, 3) の list（長さ T+1）
        physics_error: 物理計算が破綻してエピソードを打ち切ったか

    第2回: 物理計算の破綻（mjWARN_BADQACC など）は、エピソードの失敗として打ち切る（評価全体を止めない）。
    12/18 の gaze_b で、キューブがテーブルの外へ落ちると注視点も床のない下へ落ち続け、注視点を基準にした
    手先の目標に腕が届かず、IK の解が可動範囲の端の間を跳ねて破綻した（どちらも既に失敗が決まったエピソード）。
    """
    obs, _ = env.reset(seed=seed)
    executor.reset()
    if ik is not None:
        ik.reset(obs["agent_pos"])
    frames, max_reward, steps = [], 0, 0
    physics_error = False
    images = None
    while True:
        # 注視点は今の時刻（観測と同じ時刻）のシミュレータの真値（オラクル）。行動の座標系と注視カメラで使う
        p = gaze_point(env, task) if (space in GAZE_SPACES or needs_gaze(views)) else None
        if renderer is not None:
            images = renderer.render_views(views, p)
        if record:
            # top_render は観測の top と同じカメラなので、右に並べない
            extra = None if views == ("top_render",) else images
            frames.append(
                annotate(
                    compose(obs["pixels"]["top"], extra),
                    f"seed {seed}  t={steps}  reward={max_reward}",
                )
            )
        # 推論が必要な時刻にだけ predict が呼ばれる（partial で現在の観測を渡しておく）
        if space == "joint":
            action = executor.act(partial(predict, policy, obs, device, timings, images))
        else:
            action = executor.act(
                lambda obs=obs, p=p, images=images: space_to_world(
                    predict(policy, obs, device, timings, images), space, p
                )
            )
            assert ik is not None
            action = ik(action)
        try:
            obs, reward, terminated, truncated, _ = env.step(action.astype(np.float64))
        except PhysicsError:
            physics_error = True
            steps += 1
            break
        max_reward = max(max_reward, int(reward))
        steps += 1
        # terminated: 成功してエピソードが終わった / truncated: 最大ステップ数に達した
        if terminated or truncated:
            break
    if record:
        result = "SUCCESS" if max_reward == SUCCESS_REWARD else "FAIL"
        if physics_error:
            result += " (physics error)"
        p = gaze_point(env, task) if needs_gaze(views) else None
        # 物理計算が破綻したあとのシミュレータの状態は描画しない（最後の観測の top だけを使う）
        extra = (
            None
            if renderer is None or views == ("top_render",) or physics_error
            else renderer.render_views(views, p)
        )
        frames.append(
            annotate(compose(obs["pixels"]["top"], extra), f"seed {seed}  t={steps}  {result}")
        )
    return {
        "success": max_reward == SUCCESS_REWARD,
        "max_reward": max_reward,
        "steps": steps,
        # np.stack すると 1 エピソード約 370MB を丸ごと複製するので、list のまま書き出しに渡す
        "frames": frames if record else None,
        "physics_error": physics_error,
    }


def evaluate(
    policy: Policy,
    cfg: EvalConfig,
    task: str,
    out_dir: Path,
    space: str = "joint",
    cameras: str = "top",
) -> dict:
    """cfg.num_episodes 回ロールアウトし、成功率を計算して結果と動画を out_dir に保存する。

    出力:
        results.json                          … 設定・成功率・エピソードごとの結果
        videos/ep000_seed0_success.mp4 など    … 先頭 cfg.num_videos エピソードの動画
        videos/ep002_seed2_fail_not_lifted.mp4 など … 失敗したエピソードの動画
                                                （cfg.save_failed_videos のとき全て。末尾は失敗の型）
    """
    device = next(policy.parameters()).device
    reward_labels, failure_types = TASK_LABELS[task]
    env = make_env(task, max_episode_steps=cfg.max_steps)
    executor = ChunkExecutor(
        chunk_size=policy.chunk_size,
        query_every=cfg.query_every or policy.chunk_size,
        temporal_ensemble=cfg.temporal_ensemble,
        ensemble_coef=cfg.ensemble_coef,
    )
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)
    ik = None if space == "joint" else IKController()
    # 第2回: 入力の画像を描画し直す構成では、学習データと同じ Renderer で毎ステップ描画する
    views = check_cameras(cameras)
    renderer = None
    fixed = None
    if needs_render(cameras):
        fixed = load_fixed_target(dataset_root(task)) if needs_fixed_target(views) else None
        renderer = Renderer(env, fixed)

    episodes, timings = [], []
    pbar = tqdm(range(cfg.num_episodes), desc="eval")
    for i in pbar:
        seed = cfg.seed + i
        # 失敗するかは終わるまで分からないので、失敗を全て残すときは全エピソードを記録しておく
        record = i < cfg.num_videos or cfg.save_failed_videos
        r = rollout(
            env,
            policy,
            executor,
            seed,
            device,
            record,
            timings,
            space=space,
            task=task,
            ik=ik,
            renderer=renderer,
            views=views if renderer is not None else (),
        )
        failure_type = None if r["success"] else failure_types[r["max_reward"]]
        if r["frames"] is not None and (i < cfg.num_videos or failure_type is not None):
            tag = "success" if failure_type is None else f"fail_{failure_type}"
            path = out_dir / "videos" / f"ep{i:03d}_seed{seed}_{tag}.mp4"
            imageio.mimsave(path, r["frames"], fps=env.metadata["render_fps"])
        episodes.append(
            {
                "seed": seed,
                **{k: r[k] for k in ("success", "max_reward", "steps", "physics_error")},
                "failure_type": failure_type,
            }
        )
        pbar.set_postfix(success=f"{np.mean([e['success'] for e in episodes]):.0%}")
    env.close()

    max_rewards = np.array([e["max_reward"] for e in episodes])
    summary = {
        "success_rate": float(np.mean([e["success"] for e in episodes])),
        # 各段階まで到達したエピソードの割合（どこで失敗しがちかを見るため）
        "reached": {reward_labels[r]: float(np.mean(max_rewards >= r)) for r in range(1, 5)},
        # 失敗したエピソードの本数を型ごとに数える（成功は含めない）
        "failure_types": {
            name: int(np.sum(max_rewards == r)) for r, name in enumerate(failure_types)
        },
        # predict_chunk 1回あたりの時間。最初の数回は GPU の準備（cudnn.benchmark など）で遅いので中央値も残す
        # 物理計算の破綻で打ち切ったエピソードの本数（失敗の型にも、到達した段階で数えている）
        "physics_errors": int(sum(e["physics_error"] for e in episodes)),
        "predict_ms": {
            "mean": float(np.mean(timings) * 1000),
            "median": float(np.median(timings) * 1000),
            "calls": len(timings),
        },
    }
    if renderer is not None:
        summary["cameras"] = {"name": cameras, "views": list(views)}
        if fixed is not None:
            summary["cameras"]["fixed_target"] = fixed.tolist()
    if ik is not None:
        # 第2回: 行動を IK で関節角に戻した回数と、収束しなかった回数（片腕 1 回ずつ数える）
        summary["action_space"] = space
        summary["ik"] = ik.stats()
    # diffusion / flow_matching は同じチェックポイントをサンプラーを変えて評価するので、実際に使った設定を残す
    sampler = {name: getattr(policy, name) for name in SAMPLER_OPTIONS if hasattr(policy, name)}
    if sampler:
        summary["sampler"] = sampler
    results = {"config": {k: str(v) for k, v in vars(cfg).items()}, **summary, "episodes": episodes}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return summary


def apply_sampler_overrides(policy: Policy, cfg: EvalConfig) -> None:
    """評価の引数でサンプラー・ODE ソルバー・推論ステップ数・x̂_0 のクリップの値を上書きする。

    diffusion / flow_matching のみ。学習し直さずに比べるため。
    """
    for name in SAMPLER_OPTIONS:
        value = getattr(cfg, name)
        if value is None:
            continue
        if not hasattr(policy, name):
            raise ValueError(f"--{name.replace('_', '-')} は {type(policy).__name__} では使えない")
        setattr(policy, name, value)


def main() -> None:
    """コマンドライン引数で指定したチェックポイントを評価し、結果を表示する。"""
    cfg = parse_config(EvalConfig)
    policy, train_cfg = load_checkpoint(cfg.ckpt, device="cuda")
    apply_sampler_overrides(policy, cfg)
    # diffusion は同じチェックポイントをサンプラーを変えて何度も評価するので、出力先を分ける
    # （例: eval_ckpt_last_ddim10）。それ以外のポリシーは eval_ckpt_last のまま
    tag = ""
    if hasattr(policy, "sampler"):
        sampler = policy.sampler
        # DDPM は常に T ステップ全部を辿るので、推論ステップ数の代わりに T を付ける
        steps_attr = "num_diffusion_steps" if sampler == "ddpm" else "num_inference_steps"
        tag = f"_{sampler}{getattr(policy, steps_attr)}"
        # クリップの値を上書きしたときだけ付ける（例: eval_ckpt_last_ddim10_clip0 はクリップしない場合）
        if cfg.x0_clip is not None:
            tag += f"_clip{cfg.x0_clip:g}"
        # η も上書きしたときだけ付ける（例: eval_ckpt_last_ddim100_eta1）。DDPM には効かないので付けない
        if cfg.ddim_eta is not None and sampler == "ddim":
            tag += f"_eta{cfg.ddim_eta:g}"
    elif hasattr(policy, "solver"):
        # flow_matching も同じ理由で分ける（例: eval_ckpt_last_euler10、eval_ckpt_last_heun5）
        tag = f"_{policy.solver}{policy.num_inference_steps}"
    # temporal ensembling なしの評価は、ありの評価（既定）の結果を上書きしないよう出力先を分ける。
    # 末尾の数字は何ステップごとに推論したか（例: eval_ckpt_last_noens100、eval_ckpt_last_ddim10_noens50）
    if not cfg.temporal_ensemble:
        tag += f"_noens{cfg.query_every or policy.chunk_size}"
    # ensembling の重みの係数 m を既定から変えたときも分ける（例: eval_ckpt_last_coef0.1）
    elif cfg.ensemble_coef != EvalConfig.ensemble_coef:
        tag += f"_coef{cfg.ensemble_coef:g}"
    # 評価のシードの範囲を既定（シード 0 から 50 本）から変えたときも分ける
    # （例: eval_ckpt_last_s50n150 はシード 50〜199。既定の 50 本と合わせて 200 本として集計する）
    if cfg.seed != EvalConfig.seed or cfg.num_episodes != EvalConfig.num_episodes:
        tag += f"_s{cfg.seed}n{cfg.num_episodes}"
    out_dir = cfg.out_dir or cfg.ckpt.parent / f"eval_{cfg.ckpt.stem}{tag}"
    torch.backends.cudnn.benchmark = True

    summary = evaluate(
        policy,
        cfg,
        train_cfg.task,
        out_dir,
        space=train_cfg.action_space,
        cameras=train_cfg.cameras,
    )
    print(f"success rate: {summary['success_rate']:.1%} ({cfg.num_episodes} episodes)")
    for label in TASK_LABELS[train_cfg.task][0][1:]:
        print(f"  reached '{label}': {summary['reached'][label]:.1%}")
    print("failures: " + " / ".join(f"{k} {v}" for k, v in summary["failure_types"].items()))
    if summary["physics_errors"]:
        print(f"physics errors（物理計算の破綻で打ち切った）: {summary['physics_errors']}")
    ms = summary["predict_ms"]
    print(
        f"predict_chunk: mean {ms['mean']:.1f} ms / median {ms['median']:.1f} ms ({ms['calls']} calls)"
    )
    if "ik" in summary:
        ik = summary["ik"]
        print(
            f"IK ({summary['action_space']}): {ik['not_converged']}/{ik['calls']} not converged, "
            f"mean iters {ik['mean_iters']:.2f}"
        )
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
