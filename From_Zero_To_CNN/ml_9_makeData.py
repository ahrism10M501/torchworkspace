import numpy as np
import matplotlib.pyplot as plt

def make_spiral(N_points=100, N_classes=3, noise=0.5):
    X = np.zeros((N_points * N_classes, 2))
    y = np.zeros(N_points * N_classes, dtype='uint8')

    for j in range(N_classes):
        ix = range(N_points * j, N_points * (j + 1))
        r = np.linspace(0.0, 1, N_points) 
        # 나선의 회전 및 노이즈 추가
        t = np.linspace(j * 4, (j + 1) * 4, N_points) + np.random.randn(N_points) * noise
        
        # 극좌표계 -> 직교좌표계 변환
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = j
        
    return X, y

if __name__ == "__main__":
    X_spiral, y_spiral = make_spiral(N_points=200, N_classes=3, noise=0.3)

    plt.figure(figsize=(6, 6))
    plt.scatter(X_spiral[:, 0], X_spiral[:, 1], c=y_spiral, s=40)
    plt.title("Spiral Data")
    plt.show()