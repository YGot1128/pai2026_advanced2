"""(実行) 評価で保存したロールアウトの動画を横に並べ、ラベルを付けて、提出動画の素材を作る。

使い方（リポジトリ直下で実行）:
    bash scripts/make_videos.sh                       # 下の CLIPS をすべて作る
    bash scripts/make_videos.sh --only no3_cube_seed100
    bash scripts/make_videos.sh --list                # 素材の一覧と、元の動画が揃っているか
    （中身は uv run python -m pai_act.visualize.videos ...）

出力（既定は outputs/video/。outputs/ は .gitignore 済み）:
    <名前>.mp4          … 1920x1080、50 fps、h264（yuv420p）。YouTube にそのまま上げられる形式
    <名前>.sources.md   … 使った評価の出力先・動画のファイル・そのエピソードの結果（results.json の値）

並べ方の考え方:
    - 評価の動画は 1 ステップ 1 フレーム（50 fps）なので、先頭をそろえて並べれば同じ時刻 t のフレームが並ぶ。
      1 本ずつ速さを変えると t がずれるので変えない
    - 成功したエピソードは成功したステップで終わり、長さがそろわない。短いほうは最後のフレーム
      （SUCCESS / FAIL の表示）を止めたまま、長いほうが終わるまで見せる。ループさせると、
      どちらが先に終わったかが分からなくなる
    - 比較の中で共通の条件は上の 1 行に、画面ごとに違う条件だけを各画面の下の帯に書く
    - 帯の色はレポートの図と同じ（注視・手先の行動は青、固定は橙、比べる相手は灰）
    - 注視・固定の評価の動画は、上方カメラ (640x480) の右に画角 78° と 20° の画像が縦に並ぶ (880x480)。
      2 本を比べるときはそのままでは 20° の画像が小さいので、上方を机のまわりだけに切り取って上に、
      78° と 20° を下に並べ直す。上方カメラはポリシーに入力していないので、そう書く
    - 評価コードが動画の左上に描き込んだ「seed 3  t=…  reward=…」は残す。元の文字は小さいので、
      その部分だけを切り出して拡大し、同じ場所に重ねる
    - ラベルの文字の間隔は、レポートの図と同じ規則（数字と日本語の間に半角スペースを入れない。
      英単語の前後と、数字と英字の単位の間には入れる）
    - タイトル・図・まとめの画面は別に作り、ここでは入れない
"""

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib_fontja

FRAME_W, FRAME_H = 1920, 1080
FPS = 50  # 評価の動画と同じ（gym-aloha の render_fps）
BG = "white"
TEXT = "0x1a1a1a"
# レポートの図6.1・図6.2 と同じ色
COLOR = {"gaze": "0x257de0", "fixed": "0xf47230", "ref": "0x666666"}
FONT = Path(matplotlib_fontja.__file__).parent / "fonts" / "ipaexg.ttf"


@dataclass
class Panel:
    """並べる 1 画面。評価の動画は eval_dir と seed で、それ以外の動画は file で指定する。"""

    label: str  # 帯に書く文字
    color: str  # 帯の色（COLOR のキー）
    eval_dir: str = ""  # runs/ からの評価の出力先
    seed: int = -1  # 評価シード（物体の初期位置を決める）
    file: str = ""  # 評価以外の動画（リポジトリ直下から）
    crop: str = ""  # file の中の使う範囲（ffmpeg の crop の書き方 w:h:x:y）
    note: str = ""  # file のとき、出典に書く結果


@dataclass
class Clip:
    header: str  # 比較の中で共通の条件
    panels: list[Panel]
    # whole: 元の画面をそのまま拡大 / stack: 上方を切り取って上に、78° と 20° を下に並べ直す
    layout: str = "whole"
    scale: float = 1.45  # whole のときの拡大率
    top_label: str = ""  # 上方カメラの画像の左下に書く文字
    views: bool = False  # 78° と 20° の画像があるか（whole のときのラベル用）


ONE = "150配置中の1例"
TOP_ONLY = "上方カメラ（表示用。ポリシーには入れない）"

# 動画の素材。番号は動画の章（1: 実行の様子、2: 行動の表し方、3: カメラ、4: 自作の運動学）。
# どれも学習シード 0。配置はすべて学習外で、比較の場面は、全体の成功率の差と同じ向きの例を選んだ
CLIPS: dict[str, Clip] = {
    "no1_cube_seed52": Clip(
        header=f"transfer cube　評価シード52（学習外の配置、{ONE}）",
        panels=[Panel("注視カメラ", "gaze", "act_cube_gaze_s0/eval_ckpt_last_s50n150", 52)],
        scale=1.8,
        top_label=TOP_ONLY,
        views=True,
    ),
    "no1_insertion_seed186": Clip(
        header=f"insertion　評価シード186（学習外の配置、{ONE}）",
        panels=[Panel("注視カメラ", "gaze", "act_insertion_gaze_s0/compare_seed186", 186)],
        scale=1.8,
        top_label=TOP_ONLY,
        views=True,
    ),
    "no2_gaze_b_seed51_138": Clip(
        header="transfer cube　行動：注視座標B　同じモデルの成功例と失敗例（学習外の配置）",
        panels=[
            Panel("評価シード51：成功", "gaze", "act_gaze_b_s0/eval_ckpt_last_s50n150", 51),
            Panel(
                "評価シード138：受け渡しで落として失敗",
                "gaze",
                "act_gaze_b_s0/eval_ckpt_last_s50n150",
                138,
            ),
        ],
        top_label="上方カメラ（ポリシーの入力）",
    ),
    "no3_cube_seed100": Clip(
        header=f"transfer cube　評価シード100（学習外の配置、{ONE}）",
        panels=[
            Panel("固定カメラ", "fixed", "act_cube_fixed_s0/eval_ckpt_last_s50n150", 100),
            Panel("注視カメラ", "gaze", "act_cube_gaze_s0/compare_seed100", 100),
        ],
        layout="stack",
        top_label=TOP_ONLY,
    ),
    "no3_insertion_seed64": Clip(
        header=f"insertion　評価シード64（学習外の配置、{ONE}）",
        panels=[
            Panel("固定カメラ", "fixed", "act_insertion_fixed_s0/compare_seed64", 64),
            Panel("注視カメラ", "gaze", "act_insertion_gaze_s0/eval_ckpt_last_s0n200", 64),
        ],
        layout="stack",
        top_label=TOP_ONLY,
    ),
    "no4_fk_ik_demo0": Clip(
        header="transfer cube　デモの行動の再生（50本中の1例）",
        panels=[
            Panel(
                "手先の姿勢に直し、関節角に戻した行動",
                "gaze",
                file="outputs/replay_fk_ik/replay_ep00.mp4",
                crop="640:480:0:0",
                note="デモ 0 の FK → IK 往復再生（許容誤差 0.1 mm・0.001 rad）。成功（fk_ik_stats.npz）",
            ),
            Panel(
                "元のデモ（データセットの動画）",
                "ref",
                file="outputs/replay_fk_ik/replay_ep00.mp4",
                crop="640:480:640:0",
                note="デモ 0 の元の動画",
            ),
        ],
    ),
}

HEADER_H, BAND_H = 92, 64  # 上の 1 行と、下の帯の高さ（px）
GAP = 24  # 画面の間（px）
FONT_HEADER, FONT_BAND, FONT_VIEW = 40, 34, 24
STACK_W = 920  # stack の 1 画面の幅（px）
TABLE = "640:300:0:90"  # 上方カメラの画像のうち、机と両腕が入る範囲
HUD = "150:26:0:0"  # 評価コードが描き込んだ文字の範囲
HUD_W = 375  # 拡大した後の幅（px）


def find_video(eval_dir: Path, seed: int) -> Path:
    """評価の出力先から、そのシードの動画を 1 本探す（ファイル名は ep<i>_seed<s>_<結果>.mp4）。"""
    found = sorted((eval_dir / "videos").glob(f"ep*_seed{seed}_*.mp4"))
    if len(found) != 1:
        raise FileNotFoundError(f"{eval_dir}/videos に seed {seed} の動画が {len(found)} 本ある")
    return found[0]


def panel_video(panel: Panel, runs: Path) -> Path:
    if not panel.file:
        return find_video(runs / panel.eval_dir, panel.seed)
    if not Path(panel.file).is_file():
        raise FileNotFoundError(panel.file)
    return Path(panel.file)


def panel_result(panel: Panel, runs: Path) -> str:
    """results.json から、そのシードのエピソードの結果を 1 行にする。"""
    if panel.file:
        return panel.note
    result = json.loads((runs / panel.eval_dir / "results.json").read_text())
    ep = next(e for e in result["episodes"] if e["seed"] == panel.seed)
    ok = "成功" if ep["success"] else f"失敗（{ep['failure_type']}）"
    return f"{ok}、最大報酬 {ep['max_reward']}、{ep['steps']} ステップ"


def count_frames(path: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames"]
        + ["-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(out.stdout.strip())


def escape(text: str) -> str:
    """drawtext の text= に渡すため、フィルタの区切りに使われる文字を逃がす。"""
    for ch in ["\\", "'", ":", ",", ";", "[", "]"]:
        text = text.replace(ch, "\\" + ch)
    return text


def drawtext(text: str, size: int, color: str, x: str, y: str, box: bool = False) -> str:
    """位置は ffmpeg の式で指定する。box: 画像の上でも読めるように黒い下地を敷く。

    expansion=none で % を展開させない。
    """
    back = ":box=1:boxcolor=black@0.6:boxborderw=8" if box else ""
    return (
        f"drawtext=fontfile='{FONT}':text='{escape(text)}':expansion=none"
        f":fontsize={size}:fontcolor={color}:x={x}:y={y}{back}"
    )


def view_label(text: str, x: int, bottom: int) -> str:
    """カメラの画像の左下に、どのカメラかを書く。"""
    return drawtext(text, FONT_VIEW, "white", str(x + 14), f"{bottom}-text_h-16", box=True)


def panel_filter(clip: Clip, panel: Panel, i: int, extra: int) -> tuple[list[str], int, int]:
    """1 画面分のフィルタと、その幅・高さ（帯を含む）。出力の名前は [p<i>]。

    extra: 長いほうの画面にそろえるために、最後のフレームを止めるフレーム数。
    """
    parts = []
    src = f"[{i}:v]" + (f"crop={panel.crop}," if panel.crop else "")
    src += f"tpad=stop_mode=clone:stop={extra}"
    if clip.layout == "stack":
        w = STACK_W
        top_h, side = round(300 * w / 640), (w - 8) // 2
        h = top_h + 8 + side
        parts.append(f"{src},split=4[a{i}][b{i}][c{i}][d{i}]")
        parts.append(f"[a{i}]crop={TABLE},scale={w}:{top_h}:flags=lanczos,")
        parts[-1] += f"pad=w={w}:h={h}:x=0:y=0:color={BG}[a{i}s]"
        for name, y in (("b", 0), ("c", 240)):  # 右の列は、上が画角 78°、下が 20°
            parts.append(
                f"[{name}{i}]crop=240:240:640:{y},scale={side}:{side}:flags=lanczos[{name}{i}s]"
            )
        parts.append(f"[a{i}s][b{i}s]overlay=0:{top_h + 8}[e{i}]")
        parts.append(f"[e{i}][c{i}s]overlay={w - side}:{top_h + 8}[f{i}]")
        labels = [
            view_label(clip.top_label, 0, top_h),
            view_label("入力：画角78°", 0, h),
            view_label("入力：画角20°", w - side, h),
        ]
    else:
        src_w = 880 if clip.views else 640
        w, h = (2 * round(n * clip.scale / 2) for n in (src_w, 480))
        parts.append(f"{src},split=2[a{i}][d{i}]")
        parts.append(f"[a{i}]scale={w}:{h}:flags=lanczos[f{i}]")
        labels = [view_label(clip.top_label, 0, h)] if clip.top_label else []
        if clip.views:
            x = round(640 * clip.scale)
            labels += [
                view_label("入力：画角78°", x, h // 2),
                view_label("入力：画角20°", x, h),
            ]
    if not panel.file:  # 評価コードが描き込んだ文字を拡大して、元の場所に重ねる
        parts.append(f"[d{i}]crop={HUD},scale={HUD_W}:-2:flags=lanczos[h{i}]")
        parts.append(f"[f{i}][h{i}]overlay=0:0[g{i}]")
    else:
        parts.append(f"[d{i}]nullsink")
        parts.append(f"[f{i}]null[g{i}]")
    chain = [
        *labels,
        f"pad=w={w}:h={h + BAND_H}:x=0:y=0:color={BG}",
        f"drawbox=x=0:y={h}:w={w}:h={BAND_H}:color={COLOR[panel.color]}:t=fill",
        drawtext(panel.label, FONT_BAND, "white", f"({w}-text_w)/2", f"{h}+({BAND_H}-text_h)/2"),
    ]
    if i < len(clip.panels) - 1:
        chain.append(f"pad=w={w + GAP}:h=ih:x=0:y=0:color={BG}")
    parts.append(f"[g{i}]" + ",".join(chain) + f"[p{i}]")
    return parts, w, h + BAND_H


def build_filter(clip: Clip, frames: list[int], hold: float) -> str:
    """ffmpeg の filter_complex を組み立てる。

    各画面: 長さをそろえる → 並べ直し・拡大 → 下に帯を足してラベルを書く（panel_filter）。
    全体: 横に並べ → 1920x1080 の中央に置き、上に共通の条件を書く → 最後に hold 秒止める。
    """
    parts, h = [], 0
    for i, (panel, n) in enumerate(zip(clip.panels, frames, strict=True)):
        p, _, h = panel_filter(clip, panel, i, max(frames) - n)
        parts += p
    n = len(clip.panels)
    names = "".join(f"[p{i}]" for i in range(n))
    parts.append(f"{names}hstack=inputs={n}[s]" if n > 1 else "[p0]null[s]")
    top = (FRAME_H - HEADER_H - h) // 2
    final = [
        f"pad=w={FRAME_W}:h={FRAME_H}:x=(ow-iw)/2:y={top + HEADER_H}:color={BG}",
        drawtext(clip.header, FONT_HEADER, TEXT, "(w-text_w)/2", f"{top}+({HEADER_H}-text_h)/2"),
        f"tpad=stop_mode=clone:stop_duration={hold}",
        "format=yuv420p",
    ]
    parts.append("[s]" + ",".join(final) + "[out]")
    return ";".join(parts)


def make_clip(name: str, clip: Clip, runs: Path, out_dir: Path, hold: float) -> Path:
    videos = [panel_video(p, runs) for p in clip.panels]
    frames = [count_frames(v) for v in videos]
    out = out_dir / f"{name}.mp4"
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for v in videos:
        cmd += ["-i", str(v)]
    cmd += ["-filter_complex", build_filter(clip, frames, hold), "-map", "[out]"]
    cmd += ["-r", str(FPS), "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-threads", "4"]
    subprocess.run([*cmd, "-an", str(out)], check=True)
    results = [panel_result(p, runs) for p in clip.panels]
    write_sources(name, clip, videos, frames, results, hold, out_dir)
    return out


def write_sources(
    name: str,
    clip: Clip,
    videos: list[Path],
    frames: list[int],
    results: list[str],
    hold: float,
    out_dir: Path,
) -> None:
    """どの評価のどの動画から作ったかを残す（レポートの図の fig6_sources.md と同じ目的）。"""
    lines = [
        f"# {name}.mp4 の出典",
        "",
        "`bash scripts/make_videos.sh` が書き出したもの（src/pai_act/visualize/videos.py）。",
        "",
        f"- 上の行（共通の条件）: {clip.header}",
        f"- 等速。最後に {hold} 秒止める。短い画面は最後のフレームを止めて長さをそろえた",
        "",
        "| 画面 | 帯のラベル | 動画 | フレーム数 | 結果 |",
        "|---|---|---|---|---|",
    ]
    for i, (panel, video, n, result) in enumerate(
        zip(clip.panels, videos, frames, results, strict=True), start=1
    ):
        lines.append(f"| {i} | {panel.label} | `{video}` | {n} | {result} |")
    lines += ["", "評価の結果は、各動画の 2 つ上のディレクトリの results.json の値。"]
    (out_dir / f"{name}.sources.md").write_text("\n".join(lines) + "\n")


def list_clips(runs: Path) -> None:
    for name, clip in CLIPS.items():
        status = []
        for p in clip.panels:
            try:
                status.append(panel_video(p, runs).name)
            except FileNotFoundError as e:
                status.append(f"（ない: {e}）")
        print(f"{name}: " + ", ".join(status))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=list(CLIPS), help="作る素材（既定はすべて）")
    parser.add_argument("--list", action="store_true", help="素材の一覧と、元の動画があるか")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/video"))
    parser.add_argument("--hold", type=float, default=1.0, help="最後のフレームを止める秒数")
    args = parser.parse_args()

    if args.list:
        list_clips(args.runs)
        return
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg が見つからない（drawtext が使える ffmpeg が要る）")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = args.only or list(CLIPS)
    with ThreadPoolExecutor(3) as pool:  # 重い処理は ffmpeg の中なので、スレッドで並べれば足りる
        for out in pool.map(
            lambda n: make_clip(n, CLIPS[n], args.runs, args.out_dir, args.hold), names
        ):
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
