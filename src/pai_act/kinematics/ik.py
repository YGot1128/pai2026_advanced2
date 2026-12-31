"""片腕の逆運動学（IK）: 手先の目標の姿勢 → 関節角。減衰最小二乗法（damped least squares）で繰り返し解く。

使う場面: ポリシーが手先の姿勢で行動を出すとき（第2回の段階 2）、それを目標関節角に戻してシミュレータに渡す。
評価では毎ステップ、前のステップの関節角を初期値にして解く。

1 回の更新:
    e  = [位置の誤差 (3,); 回転の誤差 (3,)]           … pose_error。ワールド座標
    J  = jacobian(q)                                  … (6, 6)
    Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e                         … 減衰最小二乗法
    q  ← clip(q + Δq, 可動範囲)

なぜ減衰を入れるか:
    記号: J を特異値分解すると J = Σ_k σ_k u_k v_kᵀ（k = 1〜6、σ_k ≥ 0 はスカラー）。
        v_k: (6,) 関節の空間の単位ベクトル。「6 つの関節をどの比率で同時に回すか」の組み合わせ。
        u_k: (6,) 手先の速度の空間の単位ベクトル。「並進 3・回転 3 をどの比率で混ぜて動くか」の組み合わせ。
        どちらもワールド座標の 3 次元の向き（腕の伸びる向きや関節の回転軸 ω_i）ではない。
        v_k どうし・u_k どうしは直交するので J v_k = σ_k u_k。Δq = Σ_k c_k v_k（c_k = v_kᵀ Δq）、
        e = Σ_k e_k u_k（e_k = u_kᵀ e）と成分に分けると J Δq = Σ_k σ_k c_k u_k で、k ごとに独立になる。
    J が特異（最小特異値 σ_k ≈ 0）のとき、逆行列 J⁻¹ e = Σ_k (e_k / σ_k) v_k は、その k の成分 c_k が
    e_k / σ_k になり、関節角が発散する（数値例: σ_k = 10⁻⁵ なら、e_k = 1 mm が c_k = 100 rad になる）。
    減衰を入れると、k 番目の成分の倍率 1/σ_k が σ_k / (σ_k² + λ²) に変わり、σ_k → 0 の成分だけが 0 に近づく
    （σ_k ≫ λ の成分は 1/σ_k 倍で、逆行列とほぼ同じように普通に更新される）。
    この倍率は σ_k = λ のとき最大の 1 / (2λ) なので、どの姿勢でも ‖Δq‖ ≤ ‖e‖ / (2λ)（λ = 0.01 なら 50 倍まで）。
    代わりに、誤差の k 番目の成分 e_k は 1 回の更新で λ² / (σ_k² + λ²) 倍までしか減らない
    （手先の動き J Δq の k 番目の成分が、e_k の σ_k² / (σ_k² + λ²) 倍だから）。
    そのため特異点の近くや λ が大きいときは収束が遅くなり、max_iters で打ち切られうる。
    収束先は λ によらない（J が特異でなければ、Δq = 0 になるのは e = 0 のときだけ）。

Δq が最小にしている量（減衰最小二乗法の定義。更新の式は、これを解いた結果）:
    f(Δq) = ‖J Δq − e‖² + λ² ‖Δq‖²
    1 項目は「関節を Δq 動かしたときの手先の変化の予測 J Δq（1 次の近似）」と、動かしたい量 e とのずれ。
    2 項目は関節を大きく動かすことへの罰。λ は「関節を動かすことを、手先の誤差と比べてどれだけ嫌うか」の重み。
    λ = 0 なら 1 項目だけになり、普通の最小二乗法（J が正則なら逆行列 J⁻¹ e）と同じ。
    f を Δq で微分して 0 とおくと、更新の式が出る:
        f  = Δqᵀ JᵀJ Δq − 2 eᵀ J Δq + eᵀe + λ² Δqᵀ Δq   … ‖x‖² = xᵀx で展開。Δqᵀ Jᵀ e = eᵀ J Δq（スカラー）
        ∇f = 2 JᵀJ Δq − 2 Jᵀ e + 2 λ² Δq = 0           … ∇(xᵀ A x) = 2 A x（A 対称）、∇(bᵀ x) = b
        (JᵀJ + λ² I) Δq = Jᵀ e                         … 2 で割り、Δq でくくる
        Δq = (JᵀJ + λ² I)⁻¹ Jᵀ e                       … λ > 0 なら固有値が λ² 以上で、必ず逆行列を持つ
           = Jᵀ (J Jᵀ + λ² I)⁻¹ e                      … Jᵀ (J Jᵀ + λ² I) = (JᵀJ + λ² I) Jᵀ の両辺に、
                                                          左から (JᵀJ + λ² I)⁻¹、右から (J Jᵀ + λ² I)⁻¹ を掛ける
    ヘッセ行列 2 (JᵀJ + λ² I) の固有値がすべて正（f は下に凸）なので、勾配が 0 の点は最小点。
    下の形は手先の空間（6 × 6）の連立方程式を解く形で、関節が n 個でも 6 × 6 のまま（この腕は n = 6 で同じ大きさ）。
    1 次元（J = σ）では Δq = σ e / (σ² + λ²) で、上の倍率 σ / (σ² + λ²) と一致する。
    数値例: σ = 0.1、e = 0.01、λ = 0.1 なら Δq = 0.05 で f = 2.5×10⁻⁵ + 2.5×10⁻⁵ = 5.0×10⁻⁵（最小）。
    逆行列の答え e / σ = 0.1 は、ずれの項は 0 だが罰の項が 1.0×10⁻⁴ で、f はこれより大きい。

回転の誤差は、回転行列の差（R_目標 − R_今）ではなく、「今から目標へ回す回転」R_目標 R_今ᵀ の回転ベクトル
log_rot(R_目標 R_今ᵀ) で表す。ヤコビアンの下 3 行がワールド座標の角速度なので、それと同じ座標系・同じ単位（rad）にそろう。

参考: 講義「運動学」/ K. M. Lynch, F. C. Park "Modern Robotics" 6章 /
      S. R. Buss "Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and
      Damped Least Squares methods"（2004）。
"""

from dataclasses import dataclass

import numpy as np

from pai_act.kinematics.fk import JOINT_LIMITS, ee_pose
from pai_act.kinematics.jacobian import jacobian
from pai_act.kinematics.transforms import log_rot


@dataclass
class IKResult:
    """solve_ik の結果。

    Attributes:
        q: (6,) 求めた関節角 [rad]。収束しなかったときも、最後の値を入れる。
        converged: 位置と回転の誤差がどちらも許容値を下回ったか。
        iters: 更新した回数（初期値のままで収束していれば 0）。
        pos_err: 最後の位置の誤差の大きさ [m]。
        rot_err: 最後の回転の誤差の大きさ [rad]。
    """

    q: np.ndarray
    converged: bool
    iters: int
    pos_err: float
    rot_err: float


def pose_error(T_target: np.ndarray, T_current: np.ndarray) -> np.ndarray:
    """今の姿勢から目標の姿勢までの誤差。ワールド座標。

    T_target・T_current はどちらも手先（camera_focus）のワールド座標での同次変換で、中身は次のとおり:
        T = [[R, t],          R: (3, 3) = T[:3, :3] 手先の向き。列が手先の x・y・z 軸をワールド座標で表したもの
             [0, 1]]          t: (3,)   = T[:3, 3]  手先の位置 [m]（ワールド座標）
                              最後の行は [0, 0, 0, 1]

    Args:
        T_target: (4, 4) 目標の姿勢（solve_ik に渡された T_target）。
        T_current: (4, 4) 今の関節角での姿勢（ee_pose(q, side)）。

    Returns:
        (6,) [位置の差 t_目標 − t_今 (3,); 回転の差 log_rot(R_目標 R_今ᵀ) (3,)]
    """
    # Step 1: 位置の差を求める
    pos_diff = T_target[:3, 3] - T_current[:3, 3]  # (3,)
    # Step 2: 回転の差 R_目標 @ R_今ᵀ を log_rot で 3 次元にする
    rot_diff = log_rot(T_target[:3, :3] @ T_current[:3, :3].T)  # (3,)
    # Step 3: 2 つを連結して返す
    total_diff = np.concatenate((pos_diff, rot_diff), axis=0)
    return total_diff


def solve_ik(
    T_target: np.ndarray,
    q_init: np.ndarray,
    side: str,
    damping: float = 0.01,
    max_iters: int = 100,
    tol_pos: float = 1e-4,
    tol_rot: float = 1e-3,
) -> IKResult:
    """手先が T_target になる関節角を、q_init から始めて減衰最小二乗法で求める。

    既定値は、可動範囲の中ほどのランダムな姿勢を、±0.1 rad ずれた初期値から解くと、
    数回〜20 回程度の更新で収束する値（Claudeで参照実装して確かめた）。手首の特異点の近くでも発散しない。

    Args:
        T_target: (4, 4) 手先（camera_focus）の目標の姿勢。ワールド座標。
        q_init: (6,) 初期値 [rad]。評価では前のステップの関節角を渡す。この配列は書き換えない。
        side: "left" または "right"。
        damping: 減衰 λ。大きいほど特異点に強いが、収束が遅くなる。
        max_iters: 更新の回数の上限。
        tol_pos: 位置の誤差の許容値 [m]（1e-4 = 0.1 mm）。
        tol_rot: 回転の誤差の許容値 [rad]（1e-3 ≈ 0.06°）。

    Returns:
        IKResult
    """
    # Step 1: q = q_init のコピー（float64）を作る（q_init を書き換えないため）
    q = np.array(q_init, dtype=np.float64)  # (6,)
    # Step 2: 0〜max_iters 回目について、次を繰り返す
    for i in range(max_iters + 1):
        # 2-1: 誤差 e = pose_error(T_target, ee_pose(q, side)) と、位置・回転の誤差の大きさを求める
        # T_target, ee_pose(q, side): (4, 4) → error: (6,) = [位置の差 (3,); 回転の差 (3,)]
        error = pose_error(T_target, ee_pose(q, side))  # (6,)
        pos_error = np.linalg.norm(error[:3])  # () スカラー [m]
        rot_error = np.linalg.norm(error[3:])  # () スカラー [rad]
        # 2-2: 両方が許容値を下回っていたら、その時点の回数で converged=True の IKResult を返す
        if pos_error < tol_pos and rot_error < tol_rot:
            return IKResult(q, True, i, pos_error, rot_error)
        # 2-3: 最後の回（max_iters 回目）なら、更新せずにループを抜ける
        if i == max_iters:
            break
        # 2-4: J = jacobian(q, side)、Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e で更新する
        #    （逆行列を作らず np.linalg.solve(J Jᵀ + λ² I, e) を解いてから Jᵀ を掛けるほうが精度がよい）
        # J: (6, 6) = (手先の成分 [v; ω] 6, 関節 6)。2 つの 6 は意味が違う（関節が n 個なら (6, n)）
        J = jacobian(q, side)
        # np.linalg.solve(A, b) は、連立方程式 A x = b を解いて x を返す関数
        # J @ J.T: (6, n) @ (n, 6) = (6, 6) 手先の空間の行列。λ² I の 6 も手先の成分の数
        # solve((6, 6), error (6,)) → (6,) 手先の空間のベクトル
        # J.T @ (6,): (n, 6) @ (6,) = (n,) = (6,) 関節の空間に戻る
        delta_q = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), error)  # (6,)
        # 2-5: q を JOINT_LIMITS の範囲に収める（np.clip）
        # JOINT_LIMITS: (6, 2) = 関節ごとの [下限, 上限]。[:, 0]・[:, 1] はどちらも (6,)
        q = np.clip(q + delta_q, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])  # (6,) 要素ごとに収める
    # Step 3: 収束しなかったら、最後の q と誤差で converged=False、iters=max_iters の IKResult を返す
    return IKResult(q, False, max_iters, pos_error, rot_error)
