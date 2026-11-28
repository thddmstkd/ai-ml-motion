"""
p1_4_render_compare.py  (Assignment 3 - v2, 시각화 보너스)
Provided(왼쪽) / Final(오른쪽) 뼈대를 바닥면과 함께 3D로 그려서
  results_motion/compare.mp4   : 전체 영상 (ffmpeg 필요, 없으면 gif)
  results_motion/glitch_strip.png : 가장 크게 튀는 프레임 주변 9프레임
"""
import os, sys
from glob import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "results_motion")
FPS = 30
CONN = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32), (27, 31), (28, 32)]


def draw(ax, pts, color, title=None):
    ax.cla()
    g = np.linspace(-0.8, 0.8, 2)
    X, Z = np.meshgrid(g, g)
    ax.plot_surface(X, Z, np.zeros_like(X), color="#dddddd", alpha=0.5)
    for a, b in CONN:   # 화면 세로축 = y(높이), 깊이축 = z
        ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 2], pts[b, 2]], [pts[a, 1], pts[b, 1]], color=color, lw=2)
    ax.scatter([(pts[0, 0])], [pts[0, 2]], [pts[0, 1]], color=color, s=40)
    ax.set_xlim(-0.8, 0.8); ax.set_ylim(-0.8, 0.8); ax.set_zlim(0, 1.8)
    ax.view_init(elev=8, azim=-90)
    ax.set_axis_off()
    if title: ax.set_title(title, fontsize=9)


def main():
    raws = sorted(glob(os.path.join(PROC_DIR, "*_raw.npy")))
    main = next((r for r in raws if "dance" in r), raws[0])      # 댄스 영상
    base = os.path.basename(main).replace("_raw.npy", "")
    R = np.load(os.path.join(PROC_DIR, f"{base}_raw.npy"))
    Pv = np.load(os.path.join(PROC_DIR, f"{base}_target.npy"))
    Fn = np.load(os.path.join(PROC_DIR, f"{base}_refined.npy"))

    # 가장 크게 튀는 발 프레임 주변
    foot = np.minimum(R[:, 31, 1], R[:, 32, 1])
    g = int(np.argmax(np.abs(np.diff(foot, 2)))) + 1
    idx = list(range(g - 4, g + 5, 2))
    fig = plt.figure(figsize=(9, 4.2))
    for i, f in enumerate(idx):
        ax = fig.add_subplot(2, len(idx), i + 1, projection="3d")
        draw(ax, Pv[f], "#e08a1e", f"{f / FPS:.2f} s")
        ax = fig.add_subplot(2, len(idx), len(idx) + i + 1, projection="3d")
        draw(ax, Fn[f], "#1f6fd1")
    fig.text(0.01, 0.72, "Provided", rotation=90, fontsize=10, color="#e08a1e")
    fig.text(0.01, 0.25, "Final", rotation=90, fontsize=10, color="#1f6fd1")
    plt.subplots_adjust(left=0.03, right=0.99, top=0.93, bottom=0.01, wspace=0, hspace=0.05)
    plt.savefig(os.path.join(OUT_DIR, "glitch_strip.png"), dpi=200); plt.close()

    # 전체 비교 영상
    fig = plt.figure(figsize=(8, 4.5))
    a1 = fig.add_subplot(1, 2, 1, projection="3d"); a2 = fig.add_subplot(1, 2, 2, projection="3d")
    def upd(f):
        draw(a1, Pv[f], "#e08a1e", f"Provided  {f / FPS:.1f}s")
        draw(a2, Fn[f], "#1f6fd1", "Final")
    ani = animation.FuncAnimation(fig, upd, frames=len(R), interval=1000 / FPS)
    try:
        ani.save(os.path.join(OUT_DIR, "compare.mp4"), writer=animation.FFMpegWriter(fps=FPS))
    except Exception:
        ani.save(os.path.join(OUT_DIR, "compare.gif"), writer=animation.PillowWriter(fps=15))
    plt.close()
    print(f"saved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
