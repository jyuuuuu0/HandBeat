"""결과 문장, 손 크기와의 관계 계산, PDF 보고서.

화면과 PDF가 같은 문장을 쓰도록 문장은 모두 여기서 만든다.
참가자 p는 app.load_participant()가 돌려주는 dict (meta.json + stats + circle + hits)."""

import io
import re
import unicodedata
from datetime import datetime
from statistics import mean, median, stdev

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse
from scipy import stats as sstats

from pipeline_single_video import HITS_PER_PERSON

MIN_PEOPLE = 3      # 상관을 계산하는 최소 인원
SMALL_SAMPLE = 10   # 이보다 적으면 결과가 바뀔 수 있다고 알린다

TEXT = {
    "ko": {
        "space": " ", "join": ", ", "x": "좌우", "y": "상하",
        "center": "총 {n}타, 패드 거의 한가운데를 중심으로 쳤습니다.",
        "off": "총 {n}타, 평균 위치는 패드 중심에서 {where}입니다.",
        "right": "오른쪽으로 {d}cm", "left": "왼쪽으로 {d}cm", "up": "위로 {d}cm", "down": "아래로 {d}cm",
        "half": "타격의 절반이 평균 위치에서 {r}cm 안에 모여 있습니다.",
        "wide_x": "좌우(표준편차 {a}cm)가 상하({b}cm)보다 더 넓게 퍼졌습니다.",
        "wide_y": "상하(표준편차 {b}cm)가 좌우({a}cm)보다 더 넓게 퍼졌습니다.",
        "wide_same": "좌우(표준편차 {a}cm)와 상하({b}cm)로 비슷하게 퍼졌습니다.",
        "tempo": "타격 간격은 보통 {g}초로, 분당 약 {b}타입니다.",
        "excluded": "다른 타격과 동떨어진 {x}타를 빼고 {u}타로 계산했습니다.",
        "missed": "소리만 들리고 스틱이 보이지 않은 {n}번은 세지 않았습니다.",
        "trimmed": "타수를 맞추기 위해 검출된 {f}타 중 처음 {n}타만 분석했습니다.",
        "equal": "타수를 맞추기 위해 참가자마다 처음 {n}타만 분석했습니다.",
        "short": "{n}타보다 적게 검출된 참가자가 있어 타수가 같지 않습니다({list}).",
        "unsure": "소리와 스틱 움직임이 잘 맞지 않아 타격 순간이 틀렸을 수 있습니다. 장면을 넘겨보며 확인하세요.",
        "given": "입력값은 손 크기 {h}cm, 검은 원 지름 {d}cm입니다.",
        "counted": "참가자 {p}명의 타격 {n}타를 분석했습니다.",
        "average": "타격은 평균적으로 좌우 {a}cm, 상하 {b}cm(표준편차)로 퍼졌습니다.",
        "single": "타격이 퍼진 정도(표준편차)는 좌우 {a}cm, 상하 {b}cm입니다.",
        "need": "손 크기와의 관계는 참가자가 {m}명 이상일 때 계산합니다. {k}명을 더 분석하면 여기에 나옵니다.",
        "same": "참가자들의 손 크기나 분산이 모두 같아 관계를 계산할 수 없습니다.",
        "none": "손 크기와 타격이 퍼진 정도 사이에 통계적으로 뚜렷한 관계는 확인되지 않았습니다.",
        "up_x": "손이 클수록 타격이 좌우로 더 넓게 퍼지는 경향이 있습니다.",
        "up_y": "손이 클수록 타격이 상하로 더 넓게 퍼지는 경향이 있습니다.",
        "down_x": "손이 클수록 타격이 좌우로 더 좁게 모이는 경향이 있습니다.",
        "down_y": "손이 클수록 타격이 상하로 더 좁게 모이는 경향이 있습니다.",
        "up_both": "손이 클수록 타격이 좌우와 상하 모두 더 넓게 퍼지는 경향이 있습니다.",
        "down_both": "손이 클수록 타격이 좌우와 상하 모두 더 좁게 모이는 경향이 있습니다.",
        "only": "{axis} 방향에서는 뚜렷한 관계가 확인되지 않았습니다.",
        "few": "참가자가 {p}명뿐이라 사람이 추가되면 결과가 크게 바뀔 수 있습니다.",
        "method": "p값이 0.05보다 작을 때만 경향이 있다고 씁니다. 상관관계가 원인을 뜻하지는 않습니다.",
        "pads": "검은 원 지름이 참가자마다 다르게 입력되어 있습니다({list}cm). 같은 패드를 썼다면 값을 확인하세요.",
        "final_title": "손 크기와 타격 분산 최종 보고서", "person_title": "참가자 {id} 타격점 분석",
        "made": "작성일 {d}", "rel": "손 크기와 분산의 관계", "chart_x": "좌우(X) 분산", "chart_y": "상하(Y) 분산",
        "hand_axis": "손 크기 (cm)", "var_axis": "분산 (cm²)", "pads_title": "참가자별 타격 위치", "table_title": "참가자별 측정값",
        "caption": "손 {h}cm, {n}타", "axis_x": "X (좌우)", "axis_y": "Y (상하)",
        "cols": ["참가자", "손 크기\n(cm)", "타격", "계산에\n사용", "평균 X\n(cm)", "평균 Y\n(cm)", "표준편차 X\n(cm)", "표준편차 Y\n(cm)", "분산 X\n(cm²)", "분산 Y\n(cm²)"],
        "avg_row": "평균", "sd_row": "표준편차", "stat_cols": ["", "평균 (cm)", "표준편차 (cm)", "분산 (cm²)"],
        "legend": "노란 점은 계산에 쓴 타격, 빈 원은 이상치로 뺀 타격, 흰 십자는 평균 위치입니다.",
        "p": "p = {v}", "p_small": "p < 0.001",
    },
    "ja": {
        "space": "", "join": "、", "x": "左右", "y": "上下",
        "center": "全{n}打、パッドのほぼ中央を中心に打っています。",
        "off": "全{n}打、平均位置はパッドの中心から{where}です。",
        "right": "右に{d}cm", "left": "左に{d}cm", "up": "上に{d}cm", "down": "下に{d}cm",
        "half": "打撃の半数が、平均位置から{r}cm以内に集まっています。",
        "wide_x": "左右（標準偏差{a}cm）のほうが上下（{b}cm）より広くばらついています。",
        "wide_y": "上下（標準偏差{b}cm）のほうが左右（{a}cm）より広くばらついています。",
        "wide_same": "左右（標準偏差{a}cm）と上下（{b}cm）のばらつきは同程度です。",
        "tempo": "打撃の間隔はおおむね{g}秒で、1分あたり約{b}打です。",
        "excluded": "ほかの打点から大きく離れた{x}打を除き、{u}打で計算しました。",
        "missed": "音だけでスティックが映っていない{n}回は数えていません。",
        "trimmed": "打数をそろえるため、検出した{f}打のうち最初の{n}打だけを分析しました。",
        "equal": "打数をそろえるため、参加者ごとに最初の{n}打だけを分析しました。",
        "short": "検出が{n}打に満たない参加者がいるため、打数がそろっていません（{list}）。",
        "unsure": "音とスティックの動きがうまく一致しないため、打撃の瞬間がずれている可能性があります。場面を順に見て確認してください。",
        "given": "入力値は、手の大きさ{h}cm、黒い円の直径{d}cmです。",
        "counted": "参加者{p}名の打撃{n}打を分析しました。",
        "average": "打点のばらつき（標準偏差）は、平均で左右{a}cm、上下{b}cmです。",
        "single": "打点のばらつき（標準偏差）は、左右{a}cm、上下{b}cmです。",
        "need": "手の大きさとの関係は、参加者が{m}名以上のときに計算します。あと{k}名を分析すると、ここに表示されます。",
        "same": "参加者の手の大きさまたは分散がすべて同じため、関係を計算できません。",
        "none": "手の大きさと打点のばらつきの間に、統計的に明確な関係は確認されませんでした。",
        "up_x": "手が大きいほど、打点が左右に広くばらつく傾向があります。",
        "up_y": "手が大きいほど、打点が上下に広くばらつく傾向があります。",
        "down_x": "手が大きいほど、打点の左右のばらつきが小さい傾向があります。",
        "down_y": "手が大きいほど、打点の上下のばらつきが小さい傾向があります。",
        "up_both": "手が大きいほど、打点が左右にも上下にも広くばらつく傾向があります。",
        "down_both": "手が大きいほど、打点の左右と上下のばらつきがどちらも小さい傾向があります。",
        "only": "{axis}方向では、明確な関係は確認されませんでした。",
        "few": "参加者が{p}名のみのため、人数が増えると結果が大きく変わる可能性があります。",
        "method": "p値が0.05未満のときだけ「傾向がある」と記載します。相関関係は因果関係を意味しません。",
        "pads": "黒い円の直径が参加者によって異なる値で入力されています（{list}cm）。同じパッドを使った場合は、値を確認してください。",
        "final_title": "手の大きさと打点の分散 最終報告書", "person_title": "参加者 {id} 打点分析",
        "made": "作成日 {d}", "rel": "手の大きさと分散の関係", "chart_x": "左右(X)の分散", "chart_y": "上下(Y)の分散",
        "hand_axis": "手の大きさ (cm)", "var_axis": "分散 (cm²)", "pads_title": "参加者ごとの打点", "table_title": "参加者ごとの測定値",
        "caption": "手 {h}cm、{n}打", "axis_x": "X (左右)", "axis_y": "Y (上下)",
        "cols": ["参加者", "手の大きさ\n(cm)", "打撃", "計算に\n使用", "平均 X\n(cm)", "平均 Y\n(cm)", "標準偏差 X\n(cm)", "標準偏差 Y\n(cm)", "分散 X\n(cm²)", "分散 Y\n(cm²)"],
        "avg_row": "平均", "sd_row": "標準偏差", "stat_cols": ["", "平均 (cm)", "標準偏差 (cm)", "分散 (cm²)"],
        "legend": "黄色い点は計算に使った打撃、白抜きの円は外れ値として除いた打撃、白い十字は平均位置です。",
        "p": "p = {v}", "p_small": "p < 0.001",
    },
}


def say(lang, key, **values):
    return TEXT[lang][key].format(**values)


# ---------- 문장 ----------

def person_text(p, lang):
    """측정값을 문장으로 풀어 쓴다. 잘 쳤는지 평가하지는 않는다(비교할 기준 자료가 없음)."""
    s, hits = p["stats"], p["hits"]
    k, mx, my = s["cm_per_px"], s["mean_X_cm"], s["mean_Y_cm"]
    # 0.3cm 미만의 치우침은 검출 오차와 구분하기 어려워 말하지 않는다.
    where = []
    if abs(mx) >= 0.3:
        where.append(say(lang, "right" if mx > 0 else "left", d=f"{abs(mx):.1f}"))
    if abs(my) >= 0.3:
        where.append(say(lang, "up" if my > 0 else "down", d=f"{abs(my):.1f}"))
    n, used = s["n_hits_detected"], s["n_hits_used"]
    lead = say(lang, "off", n=n, where=TEXT[lang]["join"].join(where)) if where else say(lang, "center", n=n)

    half = median(np.hypot(h["X"] * k - mx, h["Y"] * k - my) for h in hits if h["used"])
    a, b = s["sd_X_cm"], s["sd_Y_cm"]
    spread = "wide_x" if a > 1.15 * b else "wide_y" if b > 1.15 * a else "wide_same"
    body = [say(lang, "half", r=f"{half:.1f}"), say(lang, spread, a=f"{a:.1f}", b=f"{b:.1f}")]
    if len(hits) >= 3:
        gap = median(np.diff([h["onset_time_s"] for h in hits]).tolist())
        body.append(say(lang, "tempo", g=f"{gap:.2f}", b=round(60 / gap)))

    note = []
    if n > used:
        note.append(say(lang, "excluded", x=n - used, u=used))
    found = s.get("n_hits_found", n)
    if found > n:
        note.append(say(lang, "trimmed", f=found, n=n))
    if s["n_onsets"] > found:
        note.append(say(lang, "missed", n=s["n_onsets"] - found))
    note.append(say(lang, "given", h=f"{p['hand_size_cm']:g}", d=f"{p['pad_diameter_cm']:g}"))
    # 소리와 스틱 움직임이 잘 맞지 않으면 타격 순간을 잘못 골랐을 수 있다.
    warn = TEXT[lang]["unsure"] if s.get("sync_rate", 1) < 0.6 else ""
    return {"lead": lead, "body": TEXT[lang]["space"].join(body), "note": TEXT[lang]["space"].join(note), "warn": warn}


def relations(people):
    """손 크기와 X/Y 분산의 상관과 회귀직선. 계산할 수 없으면 None."""
    hand = [p["hand_size_cm"] for p in people]
    var = {a: [p["stats"][f"var_{a.upper()}_cm2"] for p in people] for a in "xy"}
    if len(people) < MIN_PEOPLE or min(len(set(v)) for v in (hand, *var.values())) < 2:
        return None
    out = {}
    for a, v in var.items():
        fit = sstats.linregress(hand, v)
        out[a] = {"r": float(fit.rvalue), "p": float(fit.pvalue),
                  "slope": float(fit.slope), "intercept": float(fit.intercept)}
    return out


def final_text(people, rel, lang):
    """참가자 전체의 결론."""
    t = TEXT[lang]
    n = len(people)
    counted = say(lang, "counted", p=n, n=sum(p["stats"]["n_hits_detected"] for p in people))
    sd = {a: f"{mean(p['stats'][f'sd_{a}_cm'] for p in people):.1f}" for a in "XY"}
    average = say(lang, "average" if n > 1 else "single", a=sd["X"], b=sd["Y"])
    note = [say(lang, "equal", n=HITS_PER_PERSON)]
    if rel is None:
        lead = counted
        body = [average, say(lang, "need", m=MIN_PEOPLE, k=MIN_PEOPLE - n) if n < MIN_PEOPLE else t["same"]]
    else:
        trend = {a: ("up" if r["r"] > 0 else "down") for a, r in rel.items() if r["p"] < 0.05}
        body = [counted, average]
        if not trend:
            lead = t["none"]
        elif len(trend) == 2 and trend["x"] == trend["y"]:
            lead = t[trend["x"] + "_both"]
        else:
            lead = t["space"].join(t[f"{d}_{a}"] for a, d in trend.items())
            body += [say(lang, "only", axis=t[a]) for a in "xy" if a not in trend]
        if n < SMALL_SAMPLE:
            note.append(say(lang, "few", p=n))
        note.append(t["method"])
    pads = sorted({p["pad_diameter_cm"] for p in people})
    warn = [say(lang, "pads", list=", ".join(f"{d:g}" for d in pads))] if len(pads) > 1 else []
    short = [p["participant_id"] for p in people if p["stats"]["n_hits_detected"] < HITS_PER_PERSON]
    if short:
        warn.append(say(lang, "short", n=HITS_PER_PERSON, list=", ".join(short)))
    return {"lead": lead, "body": t["space"].join(body), "note": t["space"].join(note), "warn": t["space"].join(warn)}


# ---------- PDF ----------

A4 = (8.27, 11.69)
INK, GREY, LINE = "#16203a", "#5a6780", "#d5dce8"
BLUE, RIM, PAD, HIT = "#2449d8", "#c2d7f0", "#1b212b", "#ffd23f"
LEFT, RIGHT = 0.085, 0.915
FONTS = {  # 앞에서부터 설치된 글꼴을 쓴다 (Windows, macOS, Linux)
    "ko": ["Malgun Gothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR"],
    "ja": ["Yu Gothic", "Hiragino Sans", "Noto Sans CJK JP"],
}


def installed_font(lang):
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in FONTS[lang] if f in names), "DejaVu Sans")


def wrap(text, width, lang):
    """한글/한자를 2칸으로 세어 줄을 나눈다. 일본어는 띄어쓰기가 없어 글자 단위로 나누되 히라가나는 묶는다."""
    tokens = re.findall(r"[A-Za-z0-9.%²()=<-]+|[ぁ-ん]{1,8}|.", text) if lang == "ja" else re.findall(r"\S+\s*", text)
    lines, line, used = [], "", 0
    for tok in tokens:
        w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in tok.rstrip())
        if line and used + w > width and tok not in "、。）」":
            lines.append(line.rstrip())
            line, used = "", 0
        line += tok
        used += w + len(tok) - len(tok.rstrip())
    return lines + [line.rstrip()]


class Page:
    def __init__(self, lang):
        self.fig = Figure(figsize=A4)
        self.lang, self.font, self.y = lang, installed_font(lang), 0.94

    def text(self, x, y, s, size=10, color=INK, **kw):
        return self.fig.text(x, y, s, fontsize=size, color=color, fontfamily=self.font, **{"va": "top", **kw})

    def para(self, s, size=10, color=INK, gap=0.012, **kw):
        if not s:
            return
        # 한글 한 글자의 폭은 글자 크기와 거의 같다 (1칸 = 크기의 절반).
        units = int((RIGHT - LEFT) * A4[0] * 72 / (size * 0.5))
        for line in wrap(s, units, self.lang):
            self.text(LEFT, self.y, line, size, color, **kw)
            self.y -= size * 1.6 / 72 / A4[1]
        self.y -= gap

    def axes(self, x, y, w, h):
        """x, w는 쪽 너비, y, h는 쪽 높이에 대한 비율."""
        return self.fig.add_axes([x, y, w, h])

    def style(self, ax, xlabel, ylabel):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(LINE)
        ax.grid(color=LINE, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=GREY, labelsize=8, length=0)
        ax.set_xlabel(xlabel, fontfamily=self.font, fontsize=9, color=GREY)
        ax.set_ylabel(ylabel, fontfamily=self.font, fontsize=9, color=GREY)

    def table(self, rows, widths, row_h=0.022, size=8.5, head_h=None, strong=()):
        """첫 행은 머리글. widths는 열 너비의 상대값, strong은 굵게 쓸 행 번호."""
        edges = LEFT + np.cumsum([0, *widths]) / sum(widths) * (RIGHT - LEFT)
        for i, row in enumerate(rows):
            h = head_h if i == 0 and head_h else row_h
            for j, cell in enumerate(row):
                left = j == 0
                self.text(edges[j] if left else edges[j + 1], self.y - h / 2, cell, size, GREY if i == 0 else INK,
                          ha="left" if left else "right", va="center", linespacing=1.3,
                          fontweight="bold" if i in strong else "normal")
            self.y -= h
            self.fig.add_artist(_line(LEFT, RIGHT, self.y, LINE if i else GREY))


def _line(x0, x1, y, color):
    from matplotlib.lines import Line2D
    return Line2D([x0, x1], [y, y], color=color, linewidth=0.7)


def draw_pad(ax, p, big=False):
    s, r = p["stats"], p["circle"]["r"]
    ax.set_aspect("equal")
    ax.set(xlim=(-1.17, 1.17), ylim=(-1.17, 1.17))
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1.15, color=RIM, linewidth=0))
    ax.add_patch(Circle((0, 0), 1, color=PAD, linewidth=0))
    ax.plot([-1, 1], [0, 0], [0, 0], [-1, 1], color="#46525f", linewidth=0.5)
    mx, my = s["mean_X_px"] / r, s["mean_Y_px"] / r
    if big:
        per_cm = 2 / p["pad_diameter_cm"]
        for cm in range(5, 100, 5):
            if cm * per_cm > 0.96:
                break
            ax.add_patch(Circle((0, 0), cm * per_cm, fill=False, edgecolor="#46525f", linewidth=0.5))
            ax.text(0.015, -cm * per_cm + 0.015, f"{cm}cm", color="#c4ced9", fontsize=7)
        ax.add_patch(Ellipse((mx, my), 2 * s["sd_X_px"] / r, 2 * s["sd_Y_px"] / r,
                             facecolor=RIM, alpha=0.3, linewidth=0))
    for used in (True, False):
        xy = np.array([(h["X"], h["Y"]) for h in p["hits"] if h["used"] == used]).reshape(-1, 2) / r
        ax.scatter(*xy.T, s=26 if big else 5, color=HIT if used else "none",
                   edgecolor=PAD if used else "#c4ced9", linewidth=(0.8 if used else 1.1) if big else (0.2 if used else 0.5), zorder=3)
    ax.plot([mx], [my], "+", color="white", markersize=13 if big else 6, markeredgewidth=2.2 if big else 1.1, zorder=4)


def _finish(pages):
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for i, page in enumerate(pages):
            page.text(LEFT, 0.04, "HandBeat", 8, GREY)
            page.text(RIGHT, 0.04, f"{i + 1} / {len(pages)}", 8, GREY, ha="right")
            pdf.savefig(page.fig)
    buf.seek(0)
    return buf


def _heading(page, title, text):
    t = TEXT[page.lang]
    page.para(title, 11, BLUE, gap=0.004, fontweight="bold")
    page.para(t["made"].format(d=datetime.now().strftime("%Y-%m-%d")), 9, GREY, gap=0.022)
    page.para(text["lead"], 18, fontweight="bold", gap=0.01)
    page.para(text["body"], 10.5)
    page.para(text.get("warn"), 9.5, "#b3261e")
    page.para(text["note"], 9, GREY)


def person_pdf(p, lang):
    t, s = TEXT[lang], p["stats"]
    page = Page(lang)
    _heading(page, say(lang, "person_title", id=p["participant_id"]), person_text(p, lang))
    w = 0.66
    h = w * A4[0] / A4[1]
    page.y -= h + 0.005
    draw_pad(page.axes(0.5 - w / 2, page.y, w, h), p, big=True)
    page.y -= 0.014
    page.para(t["legend"], 8.5, GREY, gap=0.014)
    page.table([t["stat_cols"]] + [[t[f"axis_{a.lower()}"], *(f"{s[k]:.2f}" for k in (f"mean_{a}_cm", f"sd_{a}_cm", f"var_{a}_cm2"))]
                                   for a in "XY"], [1.2, 1, 1, 1], row_h=0.027, size=10)
    return _finish([page])


def p_text(p, lang):
    return TEXT[lang]["p_small"] if p < 0.001 else say(lang, "p", v=f"{p:.3f}")


def final_pdf(people, lang):
    t, rel = TEXT[lang], relations(people)
    first = Page(lang)
    _heading(first, t["final_title"], final_text(people, rel, lang))
    pages = [first]

    if rel:
        first.y -= 0.01
        first.para(t["rel"], 13, fontweight="bold", gap=0.012)
        h, w = 0.215, 0.36
        hand = np.array([p["hand_size_cm"] for p in people])
        for a, x in (("x", LEFT + 0.045), ("y", RIGHT - w)):
            r = rel[a]
            first.text(x, first.y, t[f"chart_{a}"], 10.5, fontweight="bold")
            first.text(x, first.y - 0.02, f"r = {r['r']:.3f},  {p_text(r['p'], lang)},  n = {len(people)}", 9, GREY)
            ax = first.axes(x, first.y - 0.045 - h, w, h)
            first.style(ax, t["hand_axis"], t["var_axis"] if a == "x" else "")
            ends = np.array([hand.min(), hand.max()])
            ax.plot(ends, r["intercept"] + r["slope"] * ends, color=GREY, linewidth=1.5)
            ax.scatter(hand, [p["stats"][f"var_{a.upper()}_cm2"] for p in people], s=34, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
            ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        first.y -= 0.045 + h + 0.05

    # 참가자별 패드: 한 줄에 4명
    cols, size, row_h = 4, 0.185, 0.185 * A4[0] / A4[1] + 0.052
    page = first
    for i in range(0, len(people), cols):
        start = i == 0
        if page.y - row_h - (0.045 if start else 0) < 0.07:
            page = Page(lang)
            pages.append(page)
            start = True
        if start:
            page.para(t["pads_title"], 13, fontweight="bold", gap=0.008)
        for j, p in enumerate(people[i:i + cols]):
            x = LEFT + j * (RIGHT - LEFT - size) / (cols - 1)
            pad_h = size * A4[0] / A4[1]
            draw_pad(page.axes(x, page.y - pad_h, size, pad_h), p)
            pid = p["participant_id"]
            page.text(x + size / 2, page.y - pad_h - 0.005, pid if len(pid) <= 16 else pid[:15] + "…", 9.5, ha="center", fontweight="bold")
            page.text(x + size / 2, page.y - pad_h - 0.021,
                      say(lang, "caption", h=f"{p['hand_size_cm']:g}", n=p["stats"]["n_hits_detected"]), 8, GREY, ha="center")
        page.y -= row_h

    rows = table_rows(people)
    cells = [[str(r[0]) if len(str(r[0])) <= 14 else str(r[0])[:13] + "…", f"{r[1]:g}", str(r[2]), str(r[3]),
              *(f"{v:.2f}" for v in r[4:])] for r in rows]
    if len(people) > 1:
        columns = [[r[c] for r in rows] for c in range(1, 10)]
        for key, fn in (("avg_row", mean), ("sd_row", stdev)):
            cells.append([t[key], *(f"{fn(c) + 1e-9:.{1 if k < 3 else 2}f}" for k, c in enumerate(columns))])
    strong = len(cells) - 2 if len(people) > 1 else len(cells)
    at = 0
    while at < len(cells):
        page = pages[-1]
        room = int((page.y - 0.045 - 0.045 - 0.07) / 0.022)
        if room < min(4, len(cells) - at):
            page = Page(lang)
            pages.append(page)
            room = int((page.y - 0.09 - 0.07) / 0.022)
        page.para(t["table_title"], 13, fontweight="bold", gap=0.004)
        part = cells[at:at + room]
        page.table([t["cols"], *part], [1.4, 1, .7, .8, .9, .9, 1.25, 1.25, 1, 1], head_h=0.04, size=8,
                   strong={i + 1 for i in range(len(part)) if at + i >= strong})
        at += room
        page.y -= 0.02
    return _finish(pages)


def table_rows(people):
    keys = ("n_hits_detected", "n_hits_used", "mean_X_cm", "mean_Y_cm", "sd_X_cm", "sd_Y_cm", "var_X_cm2", "var_Y_cm2")
    return [[p["participant_id"], p["hand_size_cm"], *(p["stats"][k] for k in keys)] for p in people]
