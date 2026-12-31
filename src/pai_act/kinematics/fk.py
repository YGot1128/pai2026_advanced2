"""ALOHA の片腕（ViperX 300、6 自由度）の順運動学（FK）: 関節角 → 各リンクと手先のワールド座標での姿勢。

腕の構造は gym-aloha の MJCF（.venv/lib/python3.12/site-packages/gym_aloha/assets/vx300s_left.xml・vx300s_right.xml）
に書かれている。body が入れ子になっていて、各 body は「親の座標系から見た位置 pos」と「関節 joint（軸 axis）」を持つ。
この腕では、どの body も親と同じ向きのまま位置だけずれている（回転が付いているのは右腕の土台だけ）。

    world
     └ 土台 vx300s_{side}         pos = BASE_POS、z 軸まわりに BASE_YAW（右腕だけ 180°。左右の腕が向かい合う）
        └ shoulder_link           pos = LINK_OFFSETS[0]、関節 waist（JOINT_AXES[0]）
           └ upper_arm_link       pos = LINK_OFFSETS[1]、関節 shoulder
              └ upper_forearm_link pos = LINK_OFFSETS[2]、関節 elbow
                 └ lower_forearm_link pos = LINK_OFFSETS[3]、関節 forearm_roll
                    └ wrist_link       pos = LINK_OFFSETS[4]、関節 wrist_angle
                       └ gripper_link  pos = LINK_OFFSETS[5]、関節 wrist_rotate
                          └ camera_focus（手先） pos = EE_OFFSET。関節なし

関節は body の原点にある（joint の pos はすべて 0）。そのため、親から子への変換は
    T_親→子 = (pos だけずらす) @ (関節の軸まわりに q だけ回す)
で、根元から順に右へ掛けていけば各 body のワールド座標での姿勢になる:
    T_world→shoulder_link = T_world→土台 @ Trans(LINK_OFFSETS[0]) @ Rot(JOINT_AXES[0], q[0])
    T_world→upper_arm_link = T_world→shoulder_link @ Trans(LINK_OFFSETS[1]) @ Rot(JOINT_AXES[1], q[1])
    ...

手先の点は camera_focus（gripper_link から前に 15 cm・上に 1 cm。指先のあたり）にする。
事前検証（docs/FEASIBILITY.md）で手先として使った点と同じで、手首カメラもこの点を向いている。

関節角 q (6,) の並びは JOINT_NAMES の順で、データセットの observation.state・action の
左腕なら [0:6]、右腕なら [7:13] と同じ（[6]・[13] はグリッパー）。

参考: 講義「運動学」/ K. M. Lynch, F. C. Park "Modern Robotics" 4章。
"""

import numpy as np

from pai_act.kinematics.transforms import make_transform, rot_axis_angle

SIDES = ("left", "right")
JOINT_NAMES = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
LINK_NAMES = (
    "shoulder_link",
    "upper_arm_link",
    "upper_forearm_link",
    "lower_forearm_link",
    "wrist_link",
    "gripper_link",
)
EE_NAME = "camera_focus"

# Step 1: 腕の寸法と関節の定数を、MJCF（上の docstring の vx300s_left.xml・vx300s_right.xml）から読み取って書く。
#         NaN を実際の値に置き換える。単位は m と rad。左右の腕で、土台より先の寸法・軸・可動範囲は同じ。
#         tests/test_fk.py の test_constants_match_mjcf で、書き写しが合っているかを確かめられる。
#   BASE_POS[side]: 土台（body vx300s_left / vx300s_right）の pos
#   BASE_YAW[side]: 土台の z 軸まわりの回転角 [rad]。左は 0。右は MJCF の euler="0 0 3.1416" の 3.1416
#                   （np.pi ではなく 3.1416 と書く。MuJoCo が読み込んだ値と 1e-9 の精度で一致させるため）
#   LINK_OFFSETS[i]: LINK_NAMES[i] の body の pos（親から見た位置）。(6, 3)
#   EE_OFFSET: camera_focus の body の pos（gripper_link から見た位置）。(3,)
#   JOINT_AXES[i]: JOINT_NAMES[i] の joint の axis。(6, 3)
#   JOINT_LIMITS[i]: JOINT_NAMES[i] の joint の range [下限, 上限]。(6, 2)
BASE_POS: dict[str, np.ndarray] = {
    "left": np.array([-0.469, 0.5, 0]),
    "right": np.array([0.469, 0.5, 0]),
}
BASE_YAW: dict[str, float] = {"left": 0.0, "right": 3.1416}
LINK_OFFSETS: np.ndarray = np.array(
    [[0, 0, 0.079], [0, 0, 0.04805], [0.05955, 0, 0.3], [0.2, 0, 0], [0.1, 0, 0], [0.069744, 0, 0]]
)  # shoulder_link, upper_arm_link, upper_forearm_link, lower_forearm_link, wrist_link, gripper_link
EE_OFFSET: np.ndarray = np.array([0.15, 0, 0.01])  # camera_focus
JOINT_AXES: np.ndarray = np.array(
    [
        [0, 0, 1.0],
        [0, 1.0, 0],
        [0, 1.0, 0],
        [1.0, 0, 0],
        [0, 1.0, 0],
        [1.0, 0, 0],
    ]  # waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate
)
JOINT_LIMITS: np.ndarray = np.array(
    [
        [-3.14158, 3.14158],
        [-1.85005, 1.25664],
        [-1.76278, 1.6057],
        [-3.14158, 3.14158],
        [-1.8675, 2.23402],
        [-3.14158, 3.14158],
    ]  # waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate
)


def base_transform(side: str) -> np.ndarray:
    """腕の土台のワールド座標での姿勢。

    Args:
        side: "left" または "right"。

    Returns:
        (4, 4) T_world→土台
    """
    # Step 1: z 軸 (0, 0, 1) まわりに BASE_YAW[side] 回す回転と、BASE_POS[side] から同次変換を作って返す
    R = rot_axis_angle(np.array([0, 0, 1]), BASE_YAW[side])

    T_world_base = make_transform(R, BASE_POS[side])

    return T_world_base


def forward_kinematics(q: np.ndarray, side: str) -> np.ndarray:
    """片腕の関節角から、6 つのリンクと手先のワールド座標での姿勢を求める。

    ヤコビアン（jacobian.py）は、各関節の軸と位置をワールド座標で知る必要があるので、手先だけでなく
    途中のリンクの姿勢もまとめて返す。関節 i は LINK_NAMES[i] の body の原点にあり、
    その軸はワールド座標では frames[i, :3, :3] @ JOINT_AXES[i] になる。

    Args:
        q: (6,) 関節角 [rad]。JOINT_NAMES の順。
        side: "left" または "right"。

    Returns:
        frames: (7, 4, 4)。frames[i] は LINK_NAMES[i] の body の姿勢（i = 0〜5、関節 i の回転を掛けた後）、
                frames[6] は手先（camera_focus）の姿勢。どれもワールド座標。
        (7, 4, 4)は、腕の7か所の座標系に対するワールド座標からの同次変換行列を表す
        同次変換行列が(4,4)の形をしているため、7か所の座標系に対する同次変換行列をまとめて(7,4,4)の形で返す
    """
    # Step 1: T = base_transform(side) から始め、出力 frames (7, 4, 4) を用意する
    frames = np.zeros((7, 4, 4))
    T = base_transform(side)
    # Step 2: i = 0〜5 について、T に右から
    #         「LINK_OFFSETS[i] だけずらす同次変換」と「JOINT_AXES[i] まわりに q[i] 回す同次変換」を掛け、
    #         frames[i] に入れる
    for i in range(len(LINK_NAMES)):
        T = (
            T
            @ make_transform(np.eye(3), LINK_OFFSETS[i])
            @ make_transform(rot_axis_angle(JOINT_AXES[i], q[i]), np.zeros(3))
        )
        frames[i] = T

    # Step 3: 最後の T（gripper_link）に右から「EE_OFFSET だけずらす同次変換」を掛け、frames[6] に入れて返す
    T = T @ make_transform(np.eye(3), EE_OFFSET)
    frames[6] = T
    return frames


def ee_pose(q: np.ndarray, side: str) -> np.ndarray:
    """手先（camera_focus）のワールド座標での姿勢 (4, 4)。forward_kinematics の最後の要素。"""
    return forward_kinematics(q, side)[-1]
