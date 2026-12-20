"""
100명 데이터 통합 및 '손 크기 vs 타격 분산' 상관관계 분석
=======================================================

전제: pipeline_single_video.py 를 참가자 100명 각각의 영상에 대해 실행하면
    participant_<ID>/stats.json  (mean_X, mean_Y, var_X, var_Y, ...)
이 생긴다. 이 값들과, 따로 측정해 둔 참가자별 손 크기를 아래와 같은 CSV로
모아서 이 스크립트에 넣으면 사용자가 그린 절차(②산포도)를 그대로 생성한다.

입력 CSV 형식 (participants.csv), 한 행 = 한 명:
    participant_id, hand_size_cm, var_X, var_Y
    P001, 18.2, 1366.8, 2428.7
    P002, 19.5, ...
    ...

var_X / var_Y 단위는 pipeline_single_video.py 의 stats.json 에서 그대로 가져오면 됨
(px^2 단위로 통일해서 써도 되고, --pad-diameter-cm 을 매번 동일하게 넣어 cm^2로
통일해도 됨. 다만 촬영 거리가 참가자마다 다르면 반드시 cm 단위로 환산해서 비교할 것)

사용법:
    python aggregate_and_correlate.py participants.csv --outdir results
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sstats


def scatter_with_fit(ax, x, y, xlabel, ylabel, title):
    ax.scatter(x, y, s=40, color='#3b6ea5', alpha=0.8, edgecolor='white', linewidth=0.4)
    r, p = sstats.pearsonr(x, y)
    # 회귀직선
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, a + b * xs, color='crimson', linewidth=1.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\nPearson r = {r:.3f}  (p = {p:.4f}, n = {len(x)})")
    return r, p


def correlate(df, outdir):
    """손 크기와 var_X, var_Y의 상관을 구해 산포도 PNG와 요약 CSV를 저장한다."""
    os.makedirs(outdir, exist_ok=True)
    required = {"hand_size_cm", "var_X", "var_Y"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV에 다음 컬럼이 없습니다: {missing}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    r_x, p_x = scatter_with_fit(axes[0], df.hand_size_cm, df.var_X,
                                 "Hand size (cm)", "var(X)", "Hand size vs var(X)")
    r_y, p_y = scatter_with_fit(axes[1], df.hand_size_cm, df.var_Y,
                                 "Hand size (cm)", "var(Y)", "Hand size vs var(Y)")
    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "correlation_scatter.png"), dpi=150)
    plt.close(fig)

    summary = pd.DataFrame([
        {"metric": "var_X", "pearson_r": r_x, "p_value": p_x},
        {"metric": "var_Y", "pearson_r": r_y, "p_value": p_y},
    ])
    summary.to_csv(os.path.join(outdir, "correlation_summary.csv"), index=False)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="participant_id, hand_size_cm, var_X, var_Y 컬럼을 가진 CSV")
    ap.add_argument("--outdir", default="correlation_results")
    args = ap.parse_args()

    summary = correlate(pd.read_csv(args.csv), args.outdir)
    print(summary.to_string(index=False))
    print(f"\n결과 저장 위치: {args.outdir}/")


if __name__ == "__main__":
    main()
