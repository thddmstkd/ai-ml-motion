"""
p1_2_post_processing.py  (Assignment 3 - v2)

raw keypoint(npz) -> 보정된 모션(npy, Unity csv)
  [Provided] create_height_corrected_target : 교수님 제공 Height 보정 (수정 없이 그대로 사용)
  [Bonus]    create_refined_target          : 실험(p1_3_experiments.py)으로 고른 추가 보정
             1) Hampel filter (k=5, n=8, 5cm): 크게 튀는 값(glitch)만 골라서 교체       -> 실험 D, H
             2) Savitzky-Golay (w=7, p=2)  : 프레임 간 떨림(jitter) 제거               -> 실험 C
             3) bone length 고정            : 팔/다리 길이가 프레임마다 바뀌는 문제      -> 실험 E
             4) ground를 부드럽게 한 Height 보정 (w=9) : 발 노이즈가 몸 전체로 옮겨가는 문제 -> 실험 A, B
             5) 마지막 가벼운 스무딩 (w=5)  : 3), 4)가 다시 만든 작은 떨림 정리            -> 실험 I
             6) Unity용 CSV만: 캐릭터 기준 바닥 맞추기 : Unity에서 발이 바닥을 뚫는 문제   -> 실험 J
"""
import os, sys
import numpy as np
import pandas as pd
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)

VISUALIZE = False  # True: viser 비교 재생 (이 PC는 보안 정책이 viser(msgspec)를 막아서 False)

# 실험으로 정한 값 (근거는 p1_3_experiments.py 결과)
HAMPEL_K = 5        # 실험 D: 주변 5프레임 median과 비교
HAMPEL_N = 8        # 실험 D: 평소 편차의 8배 이상 벗어난 값만 튄 값으로 봄
HAMPEL_MIN = 0.05   # 실험 H: 그리고 5cm 이상 벗어난 값만 (거의 안 움직이는 영상에서 너무 많이 바꾸는 문제)
SG_WINDOW = 7       # 실험 C
SG_ORDER = 2        # 실험 C (2와 3은 결과가 같아서 더 단순한 2)
GROUND_WINDOW = 9   # 실험 B
FINAL_SG_WINDOW = 5 # 실험 I: 뼈 고정·높이 보정이 다시 만든 작은 떨림을 마지막에 정리

# ---- Unity 캐릭터 정보 (실험 J) ----
# 교수님 Unity(BlazeDataExtraction.cs): 골반 위치 = 데이터 골반 x human_scale(5), 팔다리는 '방향'만 데이터를 쓰고
# '길이'는 캐릭터(Ch03_nonPBR) 뼈 길이를 씀 -> 데이터와 캐릭터 다리 길이가 달라서 발이 바닥을 뚫음.
# 아래 값은 Ch03_nonPBR@T-Pose.fbx 의 T-pose 관절 위치(cm) x 0.01(파일 단위) x 4(장면의 캐릭터 scale), x축 반전(Unity 좌표)
UNITY_SCALE = 5.0
_S = 0.04
_CHAR_CM = {"Hips": [0, 102.63, -0.52],
            "LUpLeg": [6.62, 93.81, -0.97], "LLeg": [9.37, 57.73, -0.32], "LFoot": [10.46, 11.49, 0.70],
            "LToeBase": [10.09, 1.11, 13.35], "LToeEnd": [9.99, 1.0, 20.02],
            "RUpLeg": [-6.62, 93.81, -0.97], "RLeg": [-9.37, 57.73, -0.21], "RFoot": [-10.46, 11.49, 0.16],
            "RToeBase": [-10.09, 1.11, 13.44], "RToeEnd": [-9.99, 1.0, 20.12]}
CHAR = {k: np.array([-v[0], v[1], v[2]]) * _S for k, v in _CHAR_CM.items()}
for _s in "LR":   # 뒤꿈치: 발목 바로 아래, 발바닥 높이
    CHAR[_s + "Heel"] = np.array([CHAR[_s + "Foot"][0], CHAR[_s + "ToeEnd"][1], CHAR[_s + "Foot"][2] - 4 * _S])

LEFT_FOOT, RIGHT_FOOT = 31, 32


# 이 PC에서는 Windows 보안 정책이 scipy.signal DLL을 막아서 같은 계산을 numpy로 직접 구현
# (scipy savgol_filter(mode="interp"), median_filter(mode="nearest")와 결과가 같은 것 확인)
def savgol(x, window, polyorder):
    """scipy savgol_filter(mode='interp', axis=0) 와 같은 결과를 numpy로"""
    x = np.asarray(x, dtype=np.float64); T = x.shape[0]; h = window // 2
    t = np.arange(-h, h + 1)
    A = np.vander(t, polyorder + 1, increasing=True)          # (w, p+1)
    pinv = np.linalg.pinv(A)                                   # (p+1, w)
    out = np.empty_like(x)
    win = np.lib.stride_tricks.sliding_window_view(x, window, axis=0)   # (T-w+1, ..., w)
    out[h:T - h] = np.tensordot(win, pinv[0], axes=([-1], [0]))
    # 양 끝: 처음/마지막 window에 다항식을 맞춰서 그 값을 사용 (mode='interp')
    for sl, idx in ((slice(0, window), np.arange(0, h)), (slice(T - window, T), np.arange(T - h, T))):
        c = np.tensordot(pinv, x[sl], axes=([1], [0]))          # (p+1, ...)
        tt = idx - (sl.start + h)
        V = np.vander(tt, polyorder + 1, increasing=True)      # (len, p+1)
        out[idx] = np.tensordot(V, c, axes=([1], [0]))
    return out
def median_time(x, k):
    h = k // 2
    pad = np.concatenate([np.repeat(x[:1], h, 0), x, np.repeat(x[-1:], h, 0)], 0)
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, k, axis=0), axis=-1)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    pts_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq, dtype=np.float64)   # (T,33,3)


# =====================================================
# [Provided] Height correction (교수님 제공, 그대로 사용)
# =====================================================
def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """
    seq = raw_seq.copy()

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


# =====================================================
# [Bonus] 추가 보정
# =====================================================
def remove_outliers(seq, k=HAMPEL_K, n_sigma=HAMPEL_N, return_mask=False, min_dev=HAMPEL_MIN):
    """
    Hampel filter: 크게 튀는 값만 골라서 주변 k프레임 median으로 바꾼다.
    (median을 모든 프레임에 쓰면 정상 동작의 꼭짓점까지 깎임 -> 실험 D)
      dev  = |x(t) - median(주변 k프레임)|   (관절마다 3D 거리)
      기준 = n_sigma * 1.4826 * (그 관절 dev의 중앙값)   # 1.4826*MAD = 표준편차 추정
      dev > max(기준, min_dev) 인 값만 교체
    """
    med = median_time(seq, k)
    dev = np.linalg.norm(seq - med, axis=-1)                      # (T,33)
    thr = np.maximum(n_sigma * 1.4826 * np.median(dev, axis=0, keepdims=True), min_dev)
    bad = dev > thr
    out = seq.copy()
    out[bad] = med[bad]
    return (out, bad) if return_mask else out


def smooth_motion(seq, window=SG_WINDOW, polyorder=SG_ORDER):
    """프레임 간 떨림 제거: 주변 window 프레임에 polyorder차 곡선을 맞춰서 값을 정함"""
    if seq.shape[0] < window:
        return seq.copy()
    return savgol(seq, window, polyorder)


def height_correct_smooth_ground(seq, window=GROUND_WINDOW):
    """
    제공 방법과 같은데 ground(발 최저점)를 바로 쓰지 않고 시간축으로 부드럽게 한 뒤 뺀다.
    -> 발 y의 프레임 노이즈가 몸 전체 33개 관절에 그대로 더해지는 것을 막음 (실험 A, B)
    """
    out = seq.copy()
    ground = np.minimum(out[:, LEFT_FOOT, 1], out[:, RIGHT_FOOT, 1])
    if len(ground) >= window:
        ground = savgol(ground, window, 2)
    out[:, :, 1] -= ground[:, None]
    out[:, :, 1] = np.maximum(out[:, :, 1], 0)
    return out


# (parent, child) 위에서 아래 순서 -> 위 관절이 움직이면 아래도 같이 따라감
LIMB_CHAINS = {
    "upper_arm": [(11, 13), (12, 14)],   # (left, right)
    "forearm":   [(13, 15), (14, 16)],
    "thigh":     [(23, 25), (24, 26)],
    "shin":      [(25, 27), (26, 28)],
}
END_POINTS = {15: [17, 19, 21], 16: [18, 20, 22], 27: [29, 31], 28: [30, 32]}


def bone_lengths(seq):
    """뼈 대표 길이 = 전체 프레임 중앙값, 좌우 평균 (좌우 대칭)"""
    lengths = {}
    for name, pairs in LIMB_CHAINS.items():
        meds = [np.median(np.linalg.norm(seq[:, c] - seq[:, p], axis=1)) for p, c in pairs]
        lengths[name] = float(np.mean(meds))
    return lengths


def enforce_bone_lengths(seq):
    """뼈 방향은 그대로 두고 길이만 고정값으로 맞춤"""
    out = seq.copy()
    L = bone_lengths(seq)
    for name in ["upper_arm", "forearm", "thigh", "shin"]:
        for p, c in LIMB_CHAINS[name]:
            d = seq[:, c] - seq[:, p]
            d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8)
            out[:, c] = out[:, p] + d * L[name]
    for wrist, tips in END_POINTS.items():
        for t in tips:
            out[:, t] = out[:, wrist] + (seq[:, t] - seq[:, wrist])
    return out


def create_refined_target(raw_seq):
    """Bonus pipeline: Hampel -> SG smoothing -> bone length -> smooth-ground height correction -> final light SG"""
    seq = remove_outliers(raw_seq)
    seq = smooth_motion(seq)
    seq = enforce_bone_lengths(seq)       # 스무딩 '뒤'에 해야 길이가 다시 안 변함 (실험 E)
    seq = height_correct_smooth_ground(seq)
    seq = smooth_motion(seq, FINAL_SG_WINDOW)              # 마지막 가벼운 스무딩 (실험 I)
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)             # 스무딩으로 발이 바닥 아래로 내려가지 않게
    return seq


# =====================================================
# [Bonus] Unity 캐릭터 기준 바닥 맞추기 (실험 J)
# =====================================================
def _from_to(a, b):
    """a 방향을 b 방향으로 돌리는 회전행렬 (Unity Quaternion.FromToRotation 과 같음)"""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = np.dot(a, b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def unity_lowest_point(seq, scale=UNITY_SCALE):
    """
    교수님 Unity 코드와 같은 계산으로, 캐릭터 발(발끝/발가락/뒤꿈치)의 가장 낮은 높이를 프레임마다 구함 (Unity 단위)
      1) 데이터 -> Unity 좌표 (x, z 반전) x scale
      2) 골반 위치 = 양쪽 엉덩이 중간, 골반 회전 = 어깨·엉덩이로 만든 축 (ComputeRotation 과 같음)
      3) 허벅지·정강이·발 방향은 데이터, 길이는 캐릭터 뼈 길이
    """
    low = np.zeros(len(seq))
    for f in range(len(seq)):
        W = np.stack([-seq[f, :, 0], seq[f, :, 1], -seq[f, :, 2]], 1) * scale
        hip = (W[23] + W[24]) / 2
        right = W[12] - W[11]; right[1] = 0; right /= np.linalg.norm(right)
        up = (W[11] + W[12]) / 2 - hip; up /= np.linalg.norm(up)
        fwd = np.cross(right, up); fwd /= np.linalg.norm(fwd)
        R = np.stack([right, np.cross(fwd, right), fwd], 1)
        ys = []
        for s, (h, k, a, t) in {"L": (23, 25, 27, 31), "R": (24, 26, 28, 32)}.items():
            hipj = hip + R @ (CHAR[s + "UpLeg"] - CHAR["Hips"])
            d1 = W[k] - W[h]; d1 /= np.linalg.norm(d1)
            knee = hipj + d1 * np.linalg.norm(CHAR[s + "Leg"] - CHAR[s + "UpLeg"])
            d2 = W[a] - W[k]; d2 /= np.linalg.norm(d2)
            ankle = knee + d2 * np.linalg.norm(CHAR[s + "Foot"] - CHAR[s + "Leg"])
            Rf = _from_to(R @ (CHAR[s + "ToeBase"] - CHAR[s + "Foot"]), W[t] - W[a]) @ R
            for nm in ("ToeBase", "ToeEnd", "Heel"):
                ys.append((ankle + Rf @ (CHAR[s + nm] - CHAR[s + "Foot"]))[1])
        low[f] = min(ys)
    return low


def unity_ground_fix(seq, window=GROUND_WINDOW, scale=UNITY_SCALE):
    """Unity에서 캐릭터 발이 y=0 에 오도록 몸 전체 높이를 프레임마다 옮김 (옮기는 양은 부드럽게)"""
    low = unity_lowest_point(seq, scale)
    if len(low) >= window:
        low = savgol(low, window, 2)
    out = seq.copy()
    out[:, :, 1] -= low[:, None] / scale
    return out


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """
    T, n_landmarks, _ = motion.shape
    rows = []
    for t in range(T):
        for landmark in range(n_landmarks):
            x, y, z = motion[t, landmark]
            rows.append([t, landmark, float(x), float(y), float(z), 1.0])

    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Unity CSV saved: {output_path}  (frames={T}, rows={len(df)})")


def main():
    paths = sorted(glob(f"{RAW_KEYPOINTS_DIR}/*.npz"))
    print(f"Found {len(paths)} raw keypoint files")

    last = None
    for path in paths:
        base = os.path.basename(path).replace(".npz", "")
        raw_seq = load_raw_keypoints(path)                      # (T,33,3)
        np.save(os.path.join(OUT_DIR, f"{base}_raw.npy"), raw_seq)

        target_seq = create_height_corrected_target(raw_seq)    # [Provided]
        np.save(os.path.join(OUT_DIR, f"{base}_target.npy"), target_seq)
        export_unity_csv(target_seq, os.path.join(OUT_DIR, f"{base}_target.csv"))

        refined_seq = create_refined_target(raw_seq)            # [Bonus]
        np.save(os.path.join(OUT_DIR, f"{base}_refined.npy"), refined_seq)
        unity_seq = unity_ground_fix(refined_seq)               # [Bonus] Unity용: 캐릭터 발 기준 바닥 맞추기
        np.save(os.path.join(OUT_DIR, f"{base}_refined_unity.npy"), unity_seq)
        export_unity_csv(unity_seq, os.path.join(OUT_DIR, f"{base}_refined.csv"))

        print(f"Done: {base}")
        if last is None or "dance" in base:          # viser에서는 메인 댄스 영상을 보여줌
            last = (target_seq, refined_seq)

    print("\nDone processing all keypoint files.")

    if VISUALIZE and last is not None:
        from utils.viser_test import PoseViser
        vis = PoseViser(fps=30)
        print("Left: provided height correction / Right: refined")
        vis.play_two_sequences(last[0], last[1])


if __name__ == "__main__":
    main()
