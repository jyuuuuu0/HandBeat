"""
스네어드럼 스틱 타격점 자동 추출 파이프라인 (1인 영상 -> 타격좌표 CSV)
==========================================================

사용 전제
- 카메라는 패드를 정확히 수직 위(bird's-eye view)에서, 고정된 삼각대로 촬영
- 패드(검은 원) 중심을 원점(0,0)으로 하는 좌표계 사용(중심은 프레임마다 다시 잡음)
- 영상에 오디오가 함께 녹음되어 있어야 함(타격을 오디오로 먼저 찾고, 소리와
  화면의 시간차를 보정한 뒤 스틱이 가장 낮은 프레임에서 스틱 끝 좌표를 찾는 방식)

사용법
    python pipeline_single_video.py <영상경로> [--pad-diameter-cm 33] [--outdir out_참가자ID]

출력 (outdir 안에)
    circle_params.npy          검은 원의 중심/반지름 (px)
    hit_coordinates_all.csv    검출된 모든 타격점
    hit_coordinates_raw.csv    그중 분석에 쓰는 처음 59타 (이상치 제거 전)
    hit_coordinates_final.csv  이상치 제거 후 최종 타격점
    hit_scatter.png            산포도 (사용자가 그린 스케치와 동일한 형식)
    stats.json                 mean_X, mean_Y, var_X, var_Y, sd_X, sd_Y (px 및 cm)

중요: 이 스크립트는 "자동 검출 프로토타입"입니다. 100명 데이터를 본 분석에
쓰기 전에 반드시 hit_scatter.png를 사람이 육안으로 확인해서, 스틱이 아닌
다른 밝은 물체(반사광, 손 등)를 잘못 잡은 이상치가 없는지 검수하세요.
"""

import argparse
import json
import os
import shutil
import subprocess

import cv2
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HITS_PER_PERSON = 59  # 참가자끼리 타수를 맞추기 위해 처음부터 이만큼만 분석한다


def get_ffmpeg():
    """시스템 ffmpeg가 있으면 그것을, 없으면 imageio-ffmpeg에 포함된 실행파일을 쓴다."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def detect_pad_circle(video_path, n_samples=15):
    """검은 원(패드) 중심과 반지름을 영상 전체의 중앙값 프레임에서 검출한다."""
    cap = cv2.VideoCapture(video_path)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, n_frames - 1, n_samples).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    if not frames:
        raise ValueError("영상을 읽을 수 없습니다. 파일이 손상되지 않았는지, 동영상 파일이 맞는지 확인하세요.")

    median_frame = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    gray = cv2.cvtColor(median_frame, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 9)
    _, th = cv2.threshold(gray_blur, 70, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("검은 패드를 찾지 못했습니다. 패드 전체가 화면에 보이는지 확인하세요.")
    c = max(contours, key=cv2.contourArea)
    (cx, cy), radius = cv2.minEnclosingCircle(c)
    return cx, cy, radius, median_frame


def detect_hit_onsets(video_path, workdir):
    """오디오 트랙에서 타격(임팩트) 시각을 onset detection으로 찾는다."""
    audio_path = os.path.join(workdir, "audio.wav")
    proc = subprocess.run(
        [get_ffmpeg(), "-y", "-v", "error", "-i", video_path, "-vn", "-ac", "1", "-ar", "22050", audio_path],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise ValueError("영상에서 소리를 추출하지 못했습니다. 소리가 함께 녹음된 영상인지 확인하세요.")
    y, sr = librosa.load(audio_path, sr=22050)
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, backtrack=True, delta=0.15, wait=8)
    # onset_detect는 23ms 단위로만 알려준다. 파형에서 소리가 솟는 지점을 찾아 1ms 수준으로 다듬는다.
    loud = np.abs(y)
    times = []
    for onset in librosa.frames_to_time(onset_frames, sr=sr):
        start = int(max(0, onset - 0.03) * sr)
        part = loud[start:start + int(0.13 * sr)]
        times.append((start + int(np.argmax(part > 0.3 * part.max()))) / sr)
    return np.unique(times)


def find_stick_tip(frame, mask, cx, cy, radius, resting=None):
    """마스크 내부에서 스틱(밝은 나무색) 블롭을 찾고, 패드 가장자리(진입점)에서
    가장 먼 점을 '팁(타격점)'으로 정의한다. resting은 패드에 놓아둔 스틱의 배경(밝기)이다."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    masked = cv2.bitwise_and(gray, gray, mask=mask)
    _, th = cv2.threshold(masked, 90, 255, cv2.THRESH_BINARY)
    if resting is not None:
        # 놓아둔 스틱 자리는 지우되, 배경과 밝기가 달라진 곳은 치는 스틱이 겹친 것이므로 남긴다.
        still = cv2.dilate((resting > 70).astype(np.uint8), np.ones((9, 9), np.uint8))
        th[(still > 0) & (cv2.absdiff(gray, resting) < 30)] = 0
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    candidates = []
    for cc in contours:
        area = cv2.contourArea(cc)
        if area < 150:
            continue
        hull = cv2.convexHull(cc)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity < 0.5:  # 테두리를 따라 생기는 얇은 잡음 블롭 제거
            continue
        candidates.append((area, cc))
    if not candidates:
        return None
    c = max(candidates, key=lambda t: t[0])[1]

    pts = c.reshape(-1, 2).astype(np.float64)
    d_center = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    entry_pt = pts[np.argmax(d_center)]  # 패드 테두리에 가장 가까운 점 = 스틱이 들어오는 쪽
    d_entry = np.hypot(pts[:, 0] - entry_pt[0], pts[:, 1] - entry_pt[1])
    tip_pt = pts[np.argmax(d_entry)]  # 진입점에서 가장 먼 점 = 자유단(타격 지점)
    return tip_pt, cv2.contourArea(c), stick_width(th, tip_pt, radius)


def stick_width(th, tip, radius):
    """스틱 끝에서 조금 떨어진 구간의 평균 굵기(px). 구간이 보이지 않으면 NaN.

    위에서 내려다보는 카메라에서는 스틱이 패드로 내려갈수록 멀어져 가늘게 보인다.
    움직이며 흐려진 프레임은 굵게 나오므로, 가장 가는 순간이 패드에 닿은 순간이다."""
    near, far = 0.15 * radius, 0.40 * radius
    _, labels = cv2.connectedComponents(th)
    x, y = int(tip[0]), int(tip[1])
    if labels[y, x] == 0:
        return np.nan
    ys, xs = np.nonzero(labels == labels[y, x])
    d = np.hypot(xs - x, ys - y)
    if d.max() < far:
        return np.nan
    return np.count_nonzero((d >= near) & (d < far)) / (far - near)


def locate_pad(frame, radius):
    """이 프레임에서의 패드 중심. 크기가 기준 반지름과 다르면(가려짐, 오검출) None."""
    gray = cv2.medianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 9)
    _, th = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    (x, y), r = cv2.minEnclosingCircle(max(contours, key=cv2.contourArea))
    return (x, y) if abs(r - radius) < 0.03 * radius else None


def find_resting_stick(video_path, cx, cy, radius, mask_shrink=0.90, every_s=0.2, half_window_s=2.0):
    """패드 위에 가만히 놓아둔 스틱을 찾는다(다른 스틱 하나로만 치는 경우).

    패드 중심에 맞춘 화면들의 중앙값을 구간별로 내면 움직이는 스틱은 사라지고 놓인
    스틱만 남는다. 놓인 스틱도 타격의 진동으로 조금씩 밀리므로 구간마다 따로 구한다.
    반환: (시각 배열, 중앙값 화면 배열). 놓인 스틱이 없으면 None."""
    cap = cv2.VideoCapture(video_path)
    half = int(radius * 1.2)
    pad, last = (cx, cy), -np.inf
    times, views = [], []
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t - last < every_s:
            continue
        last = t
        ok, frame = cap.retrieve()
        if not ok:
            continue
        x0, y0 = (max(0, int(c - radius * 1.2)) for c in pad)
        found = locate_pad(frame[y0:int(pad[1] + radius * 1.2), x0:int(pad[0] + radius * 1.2)], radius)
        if found:
            pad = (found[0] + x0, found[1] + y0)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            times.append(t)
            views.append(cv2.getRectSubPix(gray, (2 * half, 2 * half), pad))
    cap.release()
    if not times:
        return None
    times, views = np.array(times), np.stack(views)
    inside = np.zeros((2 * half, 2 * half), np.uint8)
    cv2.circle(inside, (half, half), int(radius * mask_shrink), 1, -1)
    centers, backgrounds, areas = np.arange(times[0], times[-1] + 1, 1.0), [], []
    for c in centers:
        near = np.argsort(np.abs(times - c))[:int(2 * half_window_s / every_s)]
        bg = np.median(views[near], axis=0).astype(np.uint8)
        _, _, blobs, _ = cv2.connectedComponentsWithStats(((bg > 90) & (inside > 0)).astype(np.uint8))
        areas.append(blobs[1:, cv2.CC_STAT_AREA].max() if len(blobs) > 1 else 0)
        backgrounds.append(bg)
    # 잠깐 멈춘 스틱이 아니라 영상 내내 놓여 있을 때만 인정한다.
    if np.median(areas) < 0.03 * radius ** 2:
        return None
    return centers, np.stack(backgrounds)


def track_stick(video_path, cx, cy, radius, mask_shrink=0.90, resting=None):
    """모든 프레임에서 패드 중심과 스틱 끝을 찾는다. 스틱이 안 보이는 프레임은 NaN.
    resting(find_resting_stick의 결과)을 주면 놓아둔 스틱은 무시한다."""
    cap = cv2.VideoCapture(video_path)
    rows = []
    pad = (cx, cy)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        # 패드 주변만 잘라서 처리한다(속도, 그리고 주변의 어두운 물체 배제).
        x0, y0 = (max(0, int(c - radius * 1.2)) for c in pad)
        crop = frame[y0:int(pad[1] + radius * 1.2), x0:int(pad[0] + radius * 1.2)]
        found = locate_pad(crop, radius)
        if found:
            found = pad = (found[0] + x0, found[1] + y0)
        local = (pad[0] - x0, pad[1] - y0)
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (int(local[0]), int(local[1])), int(radius * mask_shrink), 255, -1)
        still = None
        if resting:
            bg = resting[1][int(np.argmin(np.abs(resting[0] - t)))]
            shift = np.float32([[1, 0, local[0] - (bg.shape[1] - 1) / 2], [0, 1, local[1] - (bg.shape[0] - 1) / 2]])
            still = cv2.warpAffine(bg, shift, (crop.shape[1], crop.shape[0]))
        res = find_stick_tip(crop, mask, *local, radius, still)
        tip, area, width = ((res[0][0] + x0, res[0][1] + y0), *res[1:]) if res else ((np.nan, np.nan), np.nan, np.nan)
        rows.append({
            "t": t, "px_x": tip[0], "px_y": tip[1], "blob_area": area, "stick_width": width,
            "pad_cx": found[0] if found else np.nan, "pad_cy": found[1] if found else np.nan,
        })
    cap.release()
    df = pd.DataFrame(rows)
    # 카메라가 촬영 중 조금씩 움직여도 좌표가 밀리지 않도록 패드 중심을 프레임마다 쓴다.
    for col, default in (("pad_cx", cx), ("pad_cy", cy)):
        smooth = df[col].rolling(7, center=True, min_periods=1).median()
        df[col] = smooth.interpolate(limit_direction="both").fillna(default)
    df["X"] = df.px_x - df.pad_cx
    df["Y"] = df.pad_cy - df.px_y  # Y는 위쪽이 + 가 되도록 반전
    return df


def extract_hit_coordinates(track, onset_times):
    """타격음마다 스틱이 패드에 닿은 프레임을 찾는다.

    반환: (타격점 DataFrame, 소리 대비 화면의 시간차 초, 일치율).
    시간차가 음수면 소리가 화면보다 늦다. 일치율은 화면에서 스틱이 가장 낮은 순간이
    소리로 예상한 순간과 한 프레임 안에서 맞은 타격의 비율(0~1)이다."""
    width = track.stick_width.to_numpy()
    if len(onset_times) == 0 or np.isnan(width).all():
        return pd.DataFrame(), 0.0, 0.0
    t = track.t.to_numpy()
    frame = np.median(np.diff(t))
    filled = np.where(np.isnan(width), np.nanpercentile(width, 95), width)  # 안 보이면 높이 든 것으로 본다

    # 1) 모든 타격을 겹쳐 봤을 때 스틱이 평균적으로 가장 가늘어지는(낮은) 시간차를 대략 구한다.
    gap = np.median(np.diff(onset_times)) if len(onset_times) > 1 else 0.6
    limit = min(0.3, gap / 2)
    lags = np.arange(-limit, limit + 0.005, 0.01)
    rough = lags[int(np.argmin([np.interp(onset_times + lag, t, filled).mean() for lag in lags]))]

    # 2) 타격마다 그 주변에서 가장 가는 프레임까지의 시간차를 재고, 한 프레임 폭 안에
    #    가장 많이 모이는 값을 이 영상의 시간차로 정한다. 시간차는 녹화 기기의 성질이라
    #    영상 안에서 일정하므로, 몇 타를 잘못 재더라도 흔들리지 않는다.
    half = min(0.1, gap * 0.35)
    lag = []
    for onset in onset_times:
        near = np.flatnonzero((np.abs(t - (onset + rough)) <= half) & ~np.isnan(width))
        if len(near):
            lag.append(t[near[np.argmin(width[near])]] - onset)
    lag = np.sort(lag)
    if len(lag) == 0:
        return pd.DataFrame(), 0.0, 0.0
    ends = np.searchsorted(lag, lag + frame * 1.05, side="right")
    best = int(np.argmax(ends - np.arange(len(lag))))
    group = lag[best:ends[best]]
    offset = float((group[0] + group[-1]) / 2)

    # 3) 소리 시각 + 시간차에 가장 가까운 프레임이 패드에 닿은 순간이다.
    seen = np.flatnonzero(~np.isnan(track.px_x.to_numpy()))
    rows = []
    for onset in onset_times:
        idx = int(seen[np.argmin(np.abs(t[seen] - (onset + offset)))])
        if abs(t[idx] - (onset + offset)) > frame * 1.5:
            continue  # 소리는 났지만 스틱이 화면에 없다
        f = track.iloc[idx]
        rows.append({
            "onset_time_s": onset, "video_time_s": f.t, "frame_idx": idx,
            "px_x": f.px_x, "px_y": f.px_y, "X": f.X, "Y": f.Y,
            "pad_cx": f.pad_cx, "pad_cy": f.pad_cy, "blob_area": f.blob_area, "stick_width": f.stick_width,
        })
    matched = np.count_nonzero(np.abs(lag - offset) <= frame * 1.5)
    return pd.DataFrame(rows), offset, matched / len(onset_times)


def remove_outliers_iqr(df, k=1.5):
    """중앙값 기준 거리의 IQR로 명백한 오검출(이상치)을 제거한다."""
    med_x, med_y = df.X.median(), df.Y.median()
    d = np.hypot(df.X - med_x, df.Y - med_y)
    q1, q3 = np.percentile(d, [25, 75])
    thresh = q3 + k * (q3 - q1)
    return df[d <= thresh].copy()


def save_results(df_all, outdir, radius, pad_diameter_cm, info):
    """검출된 타격 중 처음 HITS_PER_PERSON타로 통계와 산포도를 만들어 outdir에 저장한다.
    info는 stats.json에 함께 적을 검출 정보(n_onsets 등)이다."""
    df_all.to_csv(os.path.join(outdir, "hit_coordinates_all.csv"), index=False)
    df_raw = df_all.head(HITS_PER_PERSON)
    df_raw.to_csv(os.path.join(outdir, "hit_coordinates_raw.csv"), index=False)

    df = remove_outliers_iqr(df_raw)
    df.to_csv(os.path.join(outdir, "hit_coordinates_final.csv"), index=False)

    scale = None
    if pad_diameter_cm:
        scale = pad_diameter_cm / (2 * radius)  # cm per pixel

    stats = {
        **info,
        "n_hits_found": int(len(df_all)),
        "n_hits_detected": int(len(df_raw)),
        "n_hits_used": int(len(df)),
        "mean_X_px": float(df.X.mean()), "mean_Y_px": float(df.Y.mean()),
        "var_X_px2": float(df.X.var(ddof=1)), "var_Y_px2": float(df.Y.var(ddof=1)),
        "sd_X_px": float(df.X.std(ddof=1)), "sd_Y_px": float(df.Y.std(ddof=1)),
    }
    if scale:
        stats.update({
            "cm_per_px": scale,
            "mean_X_cm": stats["mean_X_px"] * scale, "mean_Y_cm": stats["mean_Y_px"] * scale,
            "var_X_cm2": stats["var_X_px2"] * scale ** 2, "var_Y_cm2": stats["var_Y_px2"] * scale ** 2,
            "sd_X_cm": stats["sd_X_px"] * scale, "sd_Y_cm": stats["sd_Y_px"] * scale,
        })

    with open(os.path.join(outdir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # 산포도 (사용자가 그린 스케치와 동일한 형식: 검은 원 + X,Y축 + 타격점)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, color='black', linewidth=1.5))
    ax.axhline(0, color='#888', linewidth=0.8)
    ax.axvline(0, color='#888', linewidth=0.8)
    ax.scatter(df.X, df.Y, s=45, color='#e07b39', alpha=0.85, edgecolor='white', linewidth=0.5, zorder=3)
    ax.scatter([stats["mean_X_px"]], [stats["mean_Y_px"]], marker='x', s=130,
               color='crimson', linewidth=2.5, zorder=4, label='mean')
    lim = radius * 1.15
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
    ax.set_xlabel('X (px, pad center = origin)')
    ax.set_ylabel('Y (px, pad center = origin)')
    ax.set_title(f"n={len(df)}  var(X)={stats['var_X_px2']:.0f}px²  var(Y)={stats['var_Y_px2']:.0f}px²")
    ax.legend(loc='upper right', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "hit_scatter.png"), dpi=150)
    plt.close(fig)
    return stats

def run_pipeline(video_path, outdir, pad_diameter_cm=None, progress=lambda msg: None):
    """영상 1개를 끝까지 분석해 outdir에 결과를 저장하고 통계를 돌려준다.
    progress는 단계가 바뀔 때마다 설명 문구를 받는 콜백(웹 화면의 진행 표시용)."""
    os.makedirs(outdir, exist_ok=True)

    progress("패드 위치를 찾는 중")
    cx, cy, radius, median_frame = detect_pad_circle(video_path)
    np.save(os.path.join(outdir, "circle_params.npy"), np.array([cx, cy, radius]))
    cv2.imwrite(os.path.join(outdir, "median_frame.png"), median_frame)

    progress("소리에서 타격 순간을 찾는 중")
    onset_times = detect_hit_onsets(video_path, outdir)
    progress(f"타격음 {len(onset_times)}개 감지, 영상 전체에서 스틱을 추적하는 중")
    resting = find_resting_stick(video_path, cx, cy, radius)
    track = track_stick(video_path, cx, cy, radius, resting=resting)
    df_raw, av_offset, sync_rate = extract_hit_coordinates(track, onset_times)
    if len(df_raw) < 2:
        raise ValueError(
            f"타격 위치를 {len(df_raw)}개만 찾아 분산을 계산할 수 없습니다 "
            f"(소리로 감지한 타격 {len(onset_times)}개). 타격음이 또렷한지, 스틱이 패드보다 밝게 보이는지 확인하세요.")

    progress("통계와 산포도를 만드는 중")
    return save_results(df_raw, outdir, radius, pad_diameter_cm, {
        "n_onsets": int(len(onset_times)),
        "resting_stick": resting is not None,  # 놓아둔 스틱을 찾아 제외했는지
        "av_offset_s": av_offset, "sync_rate": sync_rate,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--pad-diameter-cm", type=float, default=None,
                     help="검은 원의 실제 지름(cm, 바깥 흰 테두리 제외). 알고 있으면 px -> cm 환산에 사용")
    ap.add_argument("--outdir", default="pipeline_out")
    args = ap.parse_args()

    stats = run_pipeline(args.video, args.outdir, args.pad_diameter_cm)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\n결과 저장 위치: {args.outdir}/")


if __name__ == "__main__":
    main()
