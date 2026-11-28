"""
p1_3_experiments.py  (Assignment 3 - v2)
p1_2_post_processing.py 를 먼저 실행해서 data/processed 에 *_raw.npy 가 있어야 함.

실험 A  제공 Height 보정의 효과와 부작용 (왜 떨림이 늘어나나?)
실험 B  ground를 부드럽게 해서 빼면? (window sweep)
실험 C  관절 스무딩 window 고르기 (정답 있는 합성 테스트 / leave-one-out / 떨림 / 빠른 동작 보존)
실험 D  한 프레임 튐(glitch) -> median은 실패, Hampel로 튄 값만 교체
실험 E  bone length 고정: 순서(스무딩 전/후)와 부작용
실험 F  단계별 ablation, 구간(3초 정도) 단위 평균 ± 표준편차 + 합성 테스트 오차(시드 5개)
실험 G  jitter가 왜 -58% 근처에서 멈추나 (주파수)
실험 H  영상 1개 -> 2개(빠른 댄스 + 느린 태극권): 위 결론이 다른 영상에서도 맞는지
실험 I  마지막 가벼운 스무딩: 뼈 고정·높이 보정 뒤에 한 번 더 (없음 / w=5 / w=7)
실험 J  Unity 캐릭터에 입혔을 때 발이 바닥을 뚫는지 (교수님 Unity 코드와 같은 계산)

[정답 있는 합성 테스트]
  실제 데이터에는 정답 위치가 없어서 '덜 떨린다'만 잴 수 있음 -> 정답이 있는 데이터를 만들어서 오차(mm)를 잰다
  정답(GT) = raw를 fc Hz 이하만 남기고(부드러운 실제 동작이라고 가정) 뼈 길이 고정
  입력     = GT + 실제 노이즈(raw - GT, 시간을 랜덤하게 밀어서 사용) + 랜덤 3프레임에 관절 6개 튐(표준편차 12cm)
  오차     = 보정 결과와 GT의 관절 위치 차이 평균 (mm), 시드 5개 평균 ± 표준편차
  주의: 'GT는 fc Hz 이하'라는 가정이 들어가므로 fc = 4, 6, 8 Hz 세 가지로 모두 확인

결과: results_motion/experiments.txt, 그래프 png
"""
import os, sys, io
from glob import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1_2_post_processing import (create_height_corrected_target, height_correct_smooth_ground,
                                  remove_outliers, smooth_motion, enforce_bone_lengths,
                                  create_refined_target, unity_lowest_point, unity_ground_fix, UNITY_SCALE)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "results_motion")
os.makedirs(OUT_DIR, exist_ok=True)
FPS = 30
N_SEG = 4          # 한 영상을 4구간으로 나눠서 평균 ± 표준편차

BONES = {"L upper arm": (11, 13), "R upper arm": (12, 14), "L forearm": (13, 15), "R forearm": (14, 16),
         "L thigh": (23, 25), "R thigh": (24, 26), "L shin": (25, 27), "R shin": (26, 28)}

# ---------------- 평가 지표 ----------------
def jitter(s):        # 전체 관절 평균 가속도 (mm/frame^2): 작을수록 덜 떨림
    return np.linalg.norm(s[2:] - 2 * s[1:-1] + s[:-2], axis=-1).mean() * 1000

def hip_y(s):
    return (s[:, 23, 1] + s[:, 24, 1]) / 2

def hip_jitter(s):    # 골반 높이 가속도 (mm/frame^2): 몸 전체가 위아래로 흔들리는 정도
    return np.abs(np.diff(hip_y(s), 2)).mean() * 1000

def foot_y(s):
    return np.minimum(s[:, 31, 1], s[:, 32, 1])

def foot_float(s):    # 낮은 발이 바닥(0)에서 떨어진 평균 거리 (cm)
    return np.abs(foot_y(s)).mean() * 100

def blen(s, a, b):
    return np.linalg.norm(s[:, a] - s[:, b], axis=1)

def bone_cv(s):       # 뼈 길이 변동계수 (%)
    return np.mean([blen(s, a, b).std() / blen(s, a, b).mean() * 100 for a, b in BONES.values()])

def wrist_speed_kept(s, raw):   # 빠른 손 동작(상위 5% 속도)이 얼마나 남았나 (1 = 그대로)
    rel = lambda q: q[:, 16] - (q[:, 23] + q[:, 24]) / 2
    sp = lambda q: np.percentile(np.linalg.norm(np.diff(rel(q), axis=0), axis=1), 95)
    return sp(s) / sp(raw)

def lowpass(s, fc):
    X = np.fft.rfft(s - s.mean(0), axis=0); f = np.fft.rfftfreq(len(s), 1 / FPS); X[f > fc] = 0
    return np.fft.irfft(X, n=len(s), axis=0) + s.mean(0)

BODY = list(range(11, 33))
SEEDS = range(5)

def make_synthetic(R, fc, seed):
    """정답 있는 테스트 데이터 (위 설명 참고)"""
    rng = np.random.default_rng(seed)
    gt = enforce_bone_lengths(lowpass(R, fc))
    x = gt + np.roll(R - lowpass(R, fc), rng.integers(20, len(R) - 20), axis=0)
    for g in rng.choice(np.arange(10, len(R) - 10), 3, replace=False):
        x[g, rng.choice(BODY, 6, replace=False)] += rng.normal(0, 0.12, (6, 3))
    return x, gt

def syn_error(pipe, R, fc=6, height=True):
    """pipe 결과와 정답의 관절 위치 오차 (mm) -> (평균, 표준편차) over seeds"""
    errs = []
    for sd in SEEDS:
        x, gt = make_synthetic(R, fc, sd)
        ref = create_height_corrected_target(gt) if height else gt
        errs.append(np.linalg.norm(pipe(x)[:, BODY] - ref[:, BODY], axis=-1).mean() * 1000)
    return float(np.mean(errs)), float(np.std(errs))


def loo_error(x, w, p=2):
    """가운데 프레임을 가리고 주변 프레임으로 다항식 예측 -> 실제값과 오차 (mm). 작을수록 window가 적절"""
    h = w // 2
    tt = np.array([i for i in range(-h, h + 1) if i != 0])
    A = np.vander(tt, p + 1)
    pinv = np.linalg.pinv(A)[-1]                    # x=0 에서의 예측 계수
    err = []
    for t in range(h, len(x) - h):
        pred = np.tensordot(pinv, x[t + tt], axes=1)
        err.append(np.linalg.norm(pred - x[t], axis=-1).mean())
    return np.mean(err) * 1000


def main():
    raws = sorted(glob(os.path.join(PROC_DIR, "*_raw.npy")))
    if not raws:
        print("data/processed 에 _raw.npy 가 없음 -> 먼저 p1_2_post_processing.py 실행"); return
    videos = {os.path.basename(p).replace("_raw.npy", ""): np.load(p) for p in raws}
    log = io.StringIO()
    def P(*a):
        print(*a); print(*a, file=log)
    P(f"videos: {len(videos)}  frames: {[len(v) for v in videos.values()]}")
    MAIN = "dance"                           # 실험 A~G, 그래프는 댄스 영상으로 (실험 H에서 4개 전부)
    name0 = next((k for k in videos if MAIN in k), list(videos)[0])
    R = videos[name0]
    T = len(R); t = np.arange(T) / FPS

    # ---------- 실험 A ----------
    Pv = create_height_corrected_target(R)
    c = np.corrcoef(np.diff(hip_y(Pv), 2), -np.diff(foot_y(R), 2))[0, 1]
    P("\n[A] Provided height correction")
    P(f"  jitter raw {jitter(R):.1f} -> provided {jitter(Pv):.1f}  ({jitter(Pv)/jitter(R)*100-100:+.0f}%)")
    P(f"  hip jitter raw {hip_jitter(R):.2f} -> provided {hip_jitter(Pv):.2f}")
    P(f"  foot float provided {foot_float(Pv):.2f} cm")
    P(f"  corr( hip acc after correction , -foot acc raw ) = {c:.4f}")
    fa = np.abs(np.diff(foot_y(R), 2)) * 1000
    g = int(np.argmax(fa)) + 1
    P(f"  biggest foot spike: frame {g} ({g/FPS:.2f}s)  -> body moves {abs(hip_y(Pv)[g]-(hip_y(Pv)[g-4]+hip_y(Pv)[g+4])/2)*100:.1f} cm in 1 frame")

    # ---------- 실험 B ----------
    P("\n[B] smooth only the ground curve (window sweep)")
    for w in [1, 5, 9, 15, 21]:
        s = create_height_corrected_target(R) if w == 1 else height_correct_smooth_ground(R, w)
        P(f"  w={w:2d}  jitter {jitter(s):5.1f}  hip jitter {hip_jitter(s):5.2f}  foot float {foot_float(s):.2f} cm")

    # ---------- 실험 C ----------
    P("\n[C] Savitzky-Golay window (joint smoothing)")
    P("  synthetic error = mm vs ground truth (no height step), GT made with <= 4 / 6 / 8 Hz")
    sweep = []
    for w in [5, 7, 9, 11, 15]:
        S = smooth_motion(R, w, 2)
        se = [syn_error(lambda x: smooth_motion(x, w, 2), R, fc, height=False)[0] for fc in (4, 6, 8)]
        row = (w, loo_error(R, w), jitter(S), wrist_speed_kept(S, R), *se)
        sweep.append(row)
        P(f"  w={w:2d}  synthetic err 4Hz {se[0]:5.1f} / 6Hz {se[1]:5.1f} / 8Hz {se[2]:5.1f}  (worst {max(se):5.1f})"
          f"  | LOO {row[1]:5.1f}  jitter {row[2]:5.1f}  wrist kept {row[3]:.2f}")
    s2, s3 = smooth_motion(R, 9, 2), smooth_motion(R, 9, 3)
    P(f"  order 2 vs 3 (w=9, except first/last 4 frames) max diff {np.abs(s2-s3)[4:-4].max()*1000:.4f} mm")

    # ---------- 실험 D ----------
    P("\n[D] glitch: median filter vs Hampel (before SG w=7)")
    def drop(s):
        h = hip_y(height_correct_smooth_ground(s)); return abs(h[g] - (h[g-4] + h[g+4]) / 2) * 100
    from p1_2_post_processing import median_time
    cands = [("SG only", lambda x: x), ("median 5", lambda x: median_time(x, 5)), ("median 3", lambda x: median_time(x, 3))]
    cands += [(f"Hampel k5 n{n}", (lambda n: lambda x: remove_outliers(x, 5, n, min_dev=0.0))(n)) for n in (3, 5, 8)]
    cands += [("Hampel n8+5cm", lambda x: remove_outliers(x))]
    for nm, pre in cands:
        S = smooth_motion(pre(R), 7)
        se = [syn_error(lambda x: smooth_motion(pre(x), 7), R, fc, height=False)[0] for fc in (4, 6, 8)]
        rep = (np.linalg.norm(pre(R) - R, axis=-1) > 1e-9).mean() * 100
        P(f"  {nm:13s} body move at glitch {drop(S):4.1f} cm  values changed {rep:5.1f}%  jitter {jitter(S):5.1f}"
          f"  synthetic err 4/6/8Hz {se[0]:5.1f} / {se[1]:5.1f} / {se[2]:5.1f}")

    # ---------- 실험 E ----------
    P("\n[E] bone length constraint")
    base = smooth_motion(remove_outliers(R))
    for nm, s in [("raw", R), ("smooth", base), ("smooth -> bone", enforce_bone_lengths(base)),
                  ("bone -> smooth", smooth_motion(remove_outliers(enforce_bone_lengths(R))))]:
        mv = np.linalg.norm(s - base, axis=-1)[:, 11:29].mean() * 1000 if nm != "raw" else 0
        P(f"  {nm:15s} bone CV {bone_cv(s):5.2f}%  jitter {jitter(s):5.1f}  joint move vs smooth {mv:4.1f} mm")
    for nm, f in [("no bone", lambda x: height_correct_smooth_ground(smooth_motion(remove_outliers(x)))),
                  ("bone", create_refined_target)]:
        P(f"  synthetic err {nm:8s} 6Hz {syn_error(f, R)[0]:.1f} mm  (GT has fixed bones, so this favors 'bone')")
    L = {k: blen(R, a, b) for k, (a, b) in BONES.items()}
    P("  raw bone length median (cm): " + ", ".join(f"{k} {np.median(v)*100:.1f}" for k, v in L.items()))

    # ---------- 실험 F : ablation ----------
    from p1_2_post_processing import median_time
    P(f"\n[F] ablation on the main video (mean ± std over {N_SEG} segments)")
    pipes = {
        "Raw": lambda r: r,
        "Provided H": create_height_corrected_target,
        "H + smooth ground": height_correct_smooth_ground,
        "SG7 + H": lambda r: create_height_corrected_target(smooth_motion(r)),
        "Hampel + SG7 + H": lambda r: create_height_corrected_target(smooth_motion(remove_outliers(r))),
        "Hampel + SG7 + Bone + H": lambda r: create_height_corrected_target(enforce_bone_lengths(smooth_motion(remove_outliers(r)))),
        "+ smooth ground": lambda r: height_correct_smooth_ground(enforce_bone_lengths(smooth_motion(remove_outliers(r)))),
        "Final (+ last SG5)": create_refined_target,
        "v1 (SG9 + Bone + H)": lambda r: create_height_corrected_target(enforce_bone_lengths(smooth_motion(r, 9))),
        "v2 draft (Med5+SG5+B+Hs)": lambda r: height_correct_smooth_ground(enforce_bone_lengths(smooth_motion(median_time(r, 5), 5))),
    }
    table = {}
    for k, f in pipes.items():
        rows = []
        for r in [R]:
            o = f(r)
            for sg in np.array_split(np.arange(len(r)), N_SEG):
                rows.append([jitter(o[sg]) / jitter(r[sg]) * 100 - 100, hip_jitter(o[sg]),
                             foot_float(o[sg]), bone_cv(o[sg]), wrist_speed_kept(o[sg], r[sg])])
        rows = np.array(rows); m, sd = rows.mean(0), rows.std(0)
        se = syn_error(f, R, 6, height=(k != "Raw"))
        worst = max(syn_error(f, R, fc, height=(k != "Raw"))[0] for fc in (4, 6, 8))
        table[k] = (m, sd)
        P(f"  {k:26s} jitter {m[0]:+4.0f}±{sd[0]:2.0f}%  hip jit {m[1]:5.1f}±{sd[1]:4.1f}  "
          f"foot float {m[2]:.2f}±{sd[2]:.2f}cm  boneCV {m[3]:5.2f}%  wrist kept {m[4]:.2f}±{sd[4]:.2f}  "
          f"| synthetic err 6Hz {se[0]:5.1f}±{se[1]:.1f} mm, worst(4/6/8Hz) {worst:5.1f}")

    # ---------- 실험 G : jitter가 왜 -58% 근처에서 멈추나 ----------
    # jitter(가속도)에는 노이즈뿐 아니라 실제 춤 동작의 가속도도 들어있다.
    # raw에서 fc Hz 이하만 남긴 것(= 실제 동작만 있다고 가정)의 jitter = 더 내려가면 동작이 깎이는 바닥값
    P("\n[G] noise vs real motion (frequency)")
    for fc in [4, 6, 8]:
        L_ = lowpass(R, fc)
        P(f"  raw with only <= {fc} Hz : jitter {jitter(L_[3:-3]):5.1f}  ({jitter(L_[3:-3])/jitter(R)*100-100:+.0f}% vs raw)")
    def power(s):   # 골반 기준 관절 움직임의 주파수별 에너지
        x = s[:, 11:29] - (s[:, 23:24] + s[:, 24:25]) / 2; x = x - x.mean(0)
        return np.fft.rfftfreq(len(x), 1 / FPS), (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(axis=(1, 2))
    f, Pr = power(R)
    Fn_ = create_refined_target(R); _, Pf = power(Fn_)
    P(f"  final jitter {jitter(Fn_):.1f} ({jitter(Fn_)/jitter(R)*100-100:+.0f}%)")
    P(f"  energy share of raw  <3 Hz {Pr[f<3].sum()/Pr.sum()*100:.1f}%   >=8 Hz {Pr[f>=8].sum()/Pr.sum()*100:.1f}%")
    P(f"  final keeps {Pf[f<3].sum()/Pr[f<3].sum()*100:.1f}% of <3 Hz (motion), removes {100-Pf[f>=8].sum()/Pr[f>=8].sum()*100:.1f}% of >=8 Hz (noise)")

    # ---------- 실험 H : 영상 4개 ----------
    P(f"\n[H] all videos ({len(videos)})")
    H_ = create_height_corrected_target
    v1 = lambda r: H_(enforce_bone_lengths(smooth_motion(r, 9)))
    rows = []
    for nm, r in videos.items():
        Pv_ = H_(r); Fn_ = create_refined_target(r)
        corr = np.corrcoef(np.diff(hip_y(Pv_), 2), -np.diff(foot_y(r), 2))[0, 1]
        worst = {w: max(syn_error(lambda x: smooth_motion(x, w), r, fc, height=False)[0] for fc in (4, 6, 8)) for w in (5, 7, 9, 11)}
        best_w = min(worst, key=worst.get)
        rep0 = remove_outliers(r, min_dev=0.0, return_mask=True)[1].mean() * 100
        rep1 = remove_outliers(r, return_mask=True)[1].mean() * 100
        e_p, e_v1, e_f = syn_error(H_, r)[0], syn_error(v1, r)[0], syn_error(create_refined_target, r)[0]
        low = r[:, 31, 1] < r[:, 32, 1]
        switch_ps = np.abs(np.diff(low.astype(int))).sum() / (len(r) / FPS)      # 낮은 발이 바뀌는 횟수 / 초
        P(f"  {nm[:28]:28s} raw jitter {jitter(r):5.1f} -> final {jitter(Fn_):5.1f} (6Hz floor {jitter(lowpass(r, 6)[3:-3]):5.1f})"
          f" | lower-foot switches {switch_ps:.2f}/s")
        row = [len(r), jitter(Pv_) / jitter(r) * 100 - 100, corr, best_w, rep0, rep1,
               jitter(Fn_) / jitter(r) * 100 - 100, hip_jitter(Pv_), hip_jitter(Fn_), e_p, e_v1, e_f,
               wrist_speed_kept(Fn_, r), jitter(lowpass(r, 6)[3:-3]) / jitter(r) * 100 - 100]
        rows.append(row)
        P(f"  {nm[:28]:28s} T={row[0]:4d} | provided jitter {row[1]:+4.0f}% corr {row[2]:.2f} | best window {row[3]}"
          f" | Hampel changed {row[4]:4.1f}% -> with 5cm {row[5]:.1f}% | final jitter {row[6]:+4.0f}%"
          f" | hip jit provided {row[7]:5.1f} final {row[8]:4.1f} | err provided {row[9]:5.1f} v1 {row[10]:5.1f} final {row[11]:5.1f} mm"
          f" | wrist kept {row[12]:.2f} | 6Hz floor {row[13]:+.0f}%")
    a = np.array(rows, dtype=float); m, sd = a.mean(0), a.std(0)
    P(f"  mean ± std: provided jitter {m[1]:+.0f}±{sd[1]:.0f}%  final jitter {m[6]:+.0f}±{sd[6]:.0f}%  "
      f"err reduction vs provided {np.mean((1-a[:,11]/a[:,9])*100):.0f}±{np.std((1-a[:,11]/a[:,9])*100):.0f}%  "
      f"vs v1 {np.mean((1-a[:,11]/a[:,10])*100):.0f}±{np.std((1-a[:,11]/a[:,10])*100):.0f}%  wrist kept {m[12]:.2f}±{sd[12]:.2f}")

    # ---------- 실험 I : 마지막 가벼운 스무딩 ----------
    P(f"\n[I] last light smoothing after bone + height (all {len(videos)} videos, mean)")
    before = lambda r: height_correct_smooth_ground(enforce_bone_lengths(smooth_motion(remove_outliers(r))))
    def with_last(w):
        def f(r):
            o = smooth_motion(before(r), w); o[:, :, 1] = np.maximum(o[:, :, 1], 0); return o
        return f
    for nm, f in [("none", before), ("SG w=5", with_last(5)), ("SG w=7", with_last(7))]:
        a = np.array([[jitter(f(r)) / jitter(r) * 100 - 100, wrist_speed_kept(f(r), r), syn_error(f, r)[0], bone_cv(f(r)), foot_float(f(r))]
                      for r in videos.values()])
        P(f"  {nm:7s} jitter {a[:,0].mean():+.0f}% ({' / '.join(f'{v:+.0f}' for v in a[:,0])})  wrist kept {a[:,1].mean():.2f}"
          f"  synthetic err {' / '.join(f'{v:.1f}' for v in a[:,2])} mm  bone CV {a[:,3].mean():.1f}%  foot float {a[:,4].mean():.2f} cm")
    P(f"  (order: {', '.join(k[:12] for k in videos)})")

    # ---------- 실험 J : Unity 캐릭터 발 높이 ----------
    P(f"\n[J] feet of the Unity character (professor's BlazeDataExtraction.cs, human_scale {UNITY_SCALE:g})")
    P("  lowest foot point per frame, Unity units (character hip height = 4.1). below = frames under -0.1, float = frames over +0.1")
    for nm, r in videos.items():
        for lab, s_ in [("provided (_target)", create_height_corrected_target(r)),
                        ("refined, data ground", create_refined_target(r)),
                        ("refined + Unity ground (_refined.csv)", unity_ground_fix(create_refined_target(r)))]:
            lo = unity_lowest_point(s_)
            P(f"  {nm[:12]:12s} {lab:38s} mean {lo.mean():+.2f}  min {lo.min():+.2f}  below {(lo < -0.1).mean()*100:3.0f}%  float {(lo > 0.1).mean()*100:3.0f}%"
              f"  jitter {jitter(s_):5.1f}")

    with open(os.path.join(OUT_DIR, "experiments.txt"), "w", encoding="utf-8") as fh:
        fh.write(log.getvalue())

    # ================= 그래프 =================
    plt.rcParams.update({"font.size": 8})
    # 1) 문제점 (raw)
    fig, ax = plt.subplots(2, 1, figsize=(6, 3.8))
    ax[0].plot(t, foot_y(R) * 100, color="#555", lw=1.1)
    ax[0].set_title("(1) Lowest foot height (raw): not on a fixed floor", loc="left", fontsize=8.5)
    ax[0].set_ylabel("cm")
    ax[1].plot(t, blen(R, 11, 13) * 100, color="#aaa", lw=1, label="left")
    ax[1].plot(t, blen(R, 12, 14) * 100, color="#333", lw=1, label="right")
    ax[1].set_title("(2) Upper arm length (raw): changes every frame, left ≠ right", loc="left", fontsize=8.5)
    ax[1].set_ylabel("cm"); ax[1].set_xlabel("Time (s)"); ax[1].legend(ncol=2, fontsize=7, loc="lower left")
    for a in ax: a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "problems.png"), dpi=220); plt.close()

    # 2) 실험 A: 발 노이즈가 골반으로 그대로 옮겨감 + glitch
    s0, s1 = max(0, g - 45), min(T, g + 45)
    Fn = create_refined_target(R)
    fig, ax = plt.subplots(2, 1, figsize=(6, 3.8), sharex=True)
    dm = lambda x: (x[s0:s1] - x[s0:s1].mean()) * 100       # 구간 평균을 빼서 모양만 비교
    ax[0].plot(t[s0:s1], dm(-foot_y(R)), color="#999", lw=2.6, label="raw foot height (upside down)")
    ax[0].plot(t[s0:s1], dm(hip_y(Pv)), color="#e08a1e", lw=1.1, label="hip height after provided correction")
    ax[0].set_ylabel("cm"); ax[0].legend(fontsize=7, loc="lower left")
    ax[0].set_title(f"Exp A: hip follows the foot noise exactly (corr = {c:.2f})", loc="left", fontsize=8.5)
    ax[1].plot(t[s0:s1], hip_y(Pv)[s0:s1] * 100, color="#e08a1e", lw=1.3, label="Provided")
    ax[1].plot(t[s0:s1], hip_y(Fn)[s0:s1] * 100, color="#1f6fd1", lw=1.8, label="Final")
    ax[1].axvline(g / FPS, color="r", lw=.8, ls="--")
    ax[1].set_title(f"Glitch at {g/FPS:.1f}s: one bad foot frame moves the whole body", loc="left", fontsize=8.5)
    ax[1].set_ylabel("Hip height (cm)"); ax[1].set_xlabel("Time (s)"); ax[1].legend(fontsize=7, ncol=2)
    for a in ax: a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "expA.png"), dpi=220); plt.close()

    # 3) 실험 C: window sweep
    sw = np.array(sweep)
    fig, ax = plt.subplots(1, 2, figsize=(6, 2.3))
    for col, fc, c_ in [(4, 4, "#9bbbe0"), (5, 6, "#1f6fd1"), (6, 8, "#0b3a6e")]:
        ax[0].plot(sw[:, 0], sw[:, col], "o-", color=c_, label=f"truth = motion ≤ {fc} Hz")
    ax[0].axvline(7, color="#e08a1e", ls="--", lw=1)
    ax[0].legend(fontsize=6.5); ax[0].set_title("Error vs ground truth (mm) ↓", fontsize=8.5)
    ax[1].plot(sw[:, 0], sw[:, 3] * 100, "o-", color="#1f6fd1", label="fast wrist motion kept (%)")
    ax[1].plot(sw[:, 0], sw[:, 2] / jitter(R) * 100, "s--", color="#999", label="jitter left (%)")
    ax[1].legend(fontsize=6.5); ax[1].set_title("Smoothing vs detail", fontsize=8.5)
    for a in ax: a.set_xlabel("window (frames)"); a.grid(alpha=.3); a.set_xticks(sw[:, 0])
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "expC_window.png"), dpi=220); plt.close()

    print(f"\nsaved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
