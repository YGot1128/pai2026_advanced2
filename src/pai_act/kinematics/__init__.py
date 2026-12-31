"""ALOHA の腕（ViperX 300、6 自由度）の運動学（第2回）。

回転と同次変換（transforms.py）→ 順運動学（fk.py）→ ヤコビアン（jacobian.py）→ 逆運動学（ik.py）の順に積み上げる。
すべて自前実装で、NumPy だけに依存する（PyTorch・MuJoCo に依存しない）。
MuJoCo の運動学の計算は、tests/ の中で答え合わせにだけ使う。
"""
