"""佐证核对：同一「数值 gamma」规则在 digits 上是否也受尺度影响。

只用于支撑 Task 3 第 3 节的结论（gamma 必须跟着特征尺度一起迁移），
不产出 Task 2 的交付指标，digits 的正式对照与选参仍由孟令泉负责。

运行：
    .venv\\Scripts\\python.exe experiments\\member4_gamma_check_digits.py
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42


def main():
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)  # 与框架一致的 0-1 缩放
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.25, stratify=y,
                                          random_state=SEED)
    dims = Xtr.shape[1]
    g_raw = 1.0 / (dims * Xtr.var())   # 原始像素空间的数值 gamma
    g_std = 1.0 / dims                 # 标准化后（每维方差≈1）应取的值
    print(f"dims={dims} var_raw={Xtr.var():.6f} g_raw={g_raw:.6f} g_std={g_std:.6f}")

    def run(name, pipeline):
        pipeline.fit(Xtr, ytr)
        acc = accuracy_score(yva, pipeline.predict(Xva))
        print(f"{name}: acc={acc:.4f}")
        return acc

    run("D1 raw+rbf   g_raw          ", make_pipeline(SVC(kernel="rbf", C=1, gamma=g_raw)))
    run("D2 std+rbf   g_raw  (沿用)  ",
        make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma=g_raw)))
    run("D2 std+rbf   g_std  (重算)  ",
        make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma=g_std)))


if __name__ == "__main__":
    main()
