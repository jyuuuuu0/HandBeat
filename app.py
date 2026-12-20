"""
HandBeat 웹 화면
    python app.py  ->  http://127.0.0.1:5000

영상 업로드 -> pipeline_single_video.run_pipeline() 분석 -> 화면에 결과 표시.
결과는 data/participant_<ID>/ 에 저장된다.
"""

import io
import json
import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 그림 파일만 만든다 (서버 스레드에서 필요)

import cv2
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

import report
from messages_ja import translate
from pipeline_single_video import run_pipeline

DATA = Path(__file__).resolve().parent / "data"
JOBS_DIR = DATA / "_jobs"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
ID_RE = re.compile(r"[A-Za-z0-9_-]{1,40}")
DOWNLOADS = {"hit_coordinates_raw.csv", "hit_coordinates_final.csv", "hit_scatter.png", "stats.json"}

app = Flask(__name__)

# 서버가 시작될 때 이전 실행에서 중단된 작업을 정리한다 (gunicorn으로 띄워도 실행되도록 여기서 한다).
shutil.rmtree(JOBS_DIR, ignore_errors=True)
DATA.mkdir(exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 ** 3  # 4GB

# 영상 분석은 무겁고 pyplot은 스레드 안전하지 않으므로 한 번에 하나씩 처리한다.
worker = ThreadPoolExecutor(max_workers=1)
files_lock = threading.Lock()  # Windows는 열려 있는 영상을 지우거나 옮길 수 없어 읽기와 교체를 분리한다
jobs = {}  # job_id -> {"status": queued|running|done|error, "message", "participant_id"}


class ApiError(Exception):
    def __init__(self, message, status=400, **extra):
        self.body = {"error": message, **extra}
        self.status = status


def language():
    """화면의 요청은 X-Lang 헤더로, 다운로드 링크는 ?lang= 으로 언어를 알려준다."""
    return "ja" if (request.headers.get("X-Lang") or request.args.get("lang")) == "ja" else "ko"


def localized(message):
    """화면이 알려준 언어로 문구를 바꾼다."""
    return translate(message, language())


@app.errorhandler(ApiError)
def handle_api_error(e):
    return jsonify({**e.body, "error": localized(e.body["error"])}), e.status


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=localized("영상이 4GB를 넘습니다. 더 짧게 자르거나 해상도를 낮춰 올리세요.")), 413


def participant_dir(pid, must_exist=True):
    if not ID_RE.fullmatch(pid):
        raise ApiError("참가자 ID는 영문, 숫자, -, _ 만 쓸 수 있습니다 (최대 40자).")
    d = DATA / f"participant_{pid}"
    if must_exist and not (d / "meta.json").exists():
        raise ApiError("참가자를 찾을 수 없습니다.", 404)
    return d


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def positive_number(name, label):
    try:
        v = float(request.form.get(name, ""))
    except ValueError:
        v = 0
    if not 0 < v < 1000:
        raise ApiError(f"{label}에 0보다 큰 숫자를 입력하세요.")
    return v


@lru_cache(maxsize=512)
def _load(d, version):
    cx, cy, radius = np.load(d / "circle_params.npy").tolist()
    raw = pd.read_csv(d / "hit_coordinates_raw.csv")
    used = set(pd.read_csv(d / "hit_coordinates_final.csv").onset_time_s)
    raw["used"] = raw.onset_time_s.isin(used)
    return {**read_json(d / "meta.json"), "stats": read_json(d / "stats.json"),
            "circle": {"cx": cx, "cy": cy, "r": radius}, "hits": raw.to_dict(orient="records")}


def load_participant(d):
    """참가자 한 명의 입력값, 통계, 타격. 다시 분석하면 meta.json이 바뀌어 새로 읽는다."""
    return _load(d, (d / "meta.json").stat().st_mtime_ns)


def natural(pid):
    return [(0, int(x), "") if x.isdigit() else (1, 0, x.lower()) for x in re.findall(r"\d+|\D+", pid)]


def all_participants():
    with files_lock:
        out = [load_participant(d) for d in DATA.glob("participant_*") if (d / "meta.json").exists()]
    return sorted(out, key=lambda p: natural(p["participant_id"]))  # P2가 P10보다 앞에 오게


def remove_participant(d):
    """폴더를 한 번에 옮긴 뒤 지워서, 파일이 사용 중이어도 일부만 삭제되는 일이 없게 한다."""
    trash = JOBS_DIR / f"trash_{uuid.uuid4().hex}"
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        d.rename(trash)
    except PermissionError:
        raise ApiError("결과 파일을 다른 프로그램이 사용 중입니다. 파일을 닫고 다시 시도하세요.", 409)
    shutil.rmtree(trash, ignore_errors=True)


def analyze(job_id, work, video, meta):
    job = jobs[job_id]
    job["status"] = "running"
    try:
        run_pipeline(str(video), str(work), meta["pad_diameter_cm"],
                     progress=lambda msg: job.update(message=msg))
        (work / "audio.wav").unlink(missing_ok=True)
        (work / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        # 분석이 성공했을 때만 기존 결과를 교체한다.
        dest = participant_dir(meta["participant_id"], must_exist=False)
        with files_lock:
            if dest.exists():
                remove_participant(dest)
            work.rename(dest)
        job.update(status="done", message="분석을 마쳤습니다")
    except ApiError as e:
        job.update(status="error", message=e.body["error"])
    except ValueError as e:
        job.update(status="error", message=str(e))
    except Exception:
        app.logger.exception("analysis failed")
        job.update(status="error", message="분석 중 예상하지 못한 오류가 났습니다. 서버 창의 오류 내용을 확인하세요.")
    finally:
        shutil.rmtree(work, ignore_errors=True)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/analyze")
def start_analysis():
    pid = request.form.get("participant_id", "").strip()
    dest = participant_dir(pid, must_exist=False)
    hand = positive_number("hand_size_cm", "손 크기")
    pad = positive_number("pad_diameter_cm", "검은 원 지름")
    f = request.files.get("video")
    if not f or not f.filename:
        raise ApiError("영상 파일을 선택하세요.")
    ext = Path(f.filename).suffix.lower()
    if ext not in VIDEO_EXTS:
        raise ApiError(f"지원하지 않는 파일입니다. {', '.join(sorted(VIDEO_EXTS))} 파일을 올리세요.")
    if dest.exists() and request.form.get("overwrite") != "1":
        raise ApiError(f"{pid}의 결과가 이미 있습니다.", 409, exists=True)

    job_id = uuid.uuid4().hex
    work = JOBS_DIR / job_id
    work.mkdir(parents=True)
    video = work / f"video{ext}"
    f.save(video)
    meta = {
        "participant_id": pid, "hand_size_cm": hand, "pad_diameter_cm": pad,
        "video_file": video.name, "original_filename": f.filename,
        "analyzed_at": datetime.now().isoformat(timespec="seconds"),
    }
    jobs[job_id] = {"status": "queued", "message": "앞선 분석이 끝나기를 기다리는 중", "participant_id": pid}
    worker.submit(analyze, job_id, work, video, meta)
    return jsonify(job_id=job_id), 202


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    if job_id not in jobs:
        raise ApiError("작업을 찾을 수 없습니다. 서버가 다시 시작됐다면 영상을 다시 올리세요.", 404)
    job = jobs[job_id]
    return jsonify({**job, "message": localized(job["message"])})


@app.get("/api/summary")
def summary():
    """참가자 목록과 최종 결과. 그림용 타격 좌표는 패드 반지름을 1로 한 값이다."""
    people = all_participants()
    rel = report.relations(people)
    return jsonify(
        people=[{
            "participant_id": p["participant_id"], "hand_size_cm": p["hand_size_cm"], "stats": p["stats"],
            "analyzed_at": p["analyzed_at"],
            "dots": [[round(h["X"] / p["circle"]["r"], 3), round(h["Y"] / p["circle"]["r"], 3), h["used"]] for h in p["hits"]],
        } for p in people],
        relations=rel, text=report.final_text(people, rel, language()) if people else None)


@app.get("/api/participants/<pid>")
def participant(pid):
    with files_lock:
        p = load_participant(participant_dir(pid))
    return jsonify(**p, text=report.person_text(p, language()))


@app.get("/api/participants/<pid>/report.pdf")
def participant_report(pid):
    with files_lock:
        p = load_participant(participant_dir(pid))
    return send_file(report.person_pdf(p, language()), mimetype="application/pdf", as_attachment=True,
                     download_name=f"HandBeat_{pid}.pdf")


@app.delete("/api/participants/<pid>")
def delete_participant(pid):
    with files_lock:
        remove_participant(participant_dir(pid))
    return "", 204


@app.get("/api/participants/<pid>/files/<name>")
def download(pid, name):
    if name not in DOWNLOADS:
        raise ApiError("파일을 찾을 수 없습니다.", 404)
    return send_from_directory(participant_dir(pid), name, as_attachment=True, download_name=f"{pid}_{name}")


@app.get("/api/participants/<pid>/frames/<int:idx>")
def frame(pid, idx):
    """검수용: 타격 순간의 실제 프레임에 검출된 패드 원과 스틱 끝을 그려 보낸다."""
    with files_lock:
        d = participant_dir(pid)
        raw = pd.read_csv(d / "hit_coordinates_raw.csv")
        if not 0 <= idx < len(raw):
            raise ApiError("타격을 찾을 수 없습니다.", 404)
        hit = raw.iloc[idx]
        cap = cv2.VideoCapture(str(d / read_json(d / "meta.json")["video_file"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(hit.frame_idx))
        ok, img = cap.read()
        cap.release()
        r = np.load(d / "circle_params.npy")[2]
    if not ok:
        raise ApiError("영상에서 이 장면을 읽지 못했습니다.", 500)
    t = max(2, round(r / 120))
    tip = (int(hit.px_x), int(hit.px_y))
    cv2.circle(img, (int(hit.pad_cx), int(hit.pad_cy)), int(r), (255, 140, 60), t, cv2.LINE_AA)
    cv2.circle(img, tip, int(r * 0.07), (0, 0, 0), t * 3, cv2.LINE_AA)
    cv2.circle(img, tip, int(r * 0.07), (63, 210, 255), t, cv2.LINE_AA)
    scale = min(1, 1280 / max(img.shape[:2]))
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return send_file(io.BytesIO(cv2.imencode(".jpg", img)[1].tobytes()), mimetype="image/jpeg", max_age=0)


def csv_file(df, name):
    # utf-8-sig: 엑셀에서 열 때 글자가 깨지지 않는다.
    return send_file(io.BytesIO(df.to_csv(index=False).encode("utf-8-sig")), mimetype="text/csv",
                     as_attachment=True, download_name=name)


def people_or_404():
    people = all_participants()
    if not people:
        raise ApiError("아직 분석한 영상이 없습니다.", 404)
    return people


@app.get("/api/final/report.pdf")
def final_report():
    return send_file(report.final_pdf(people_or_404(), language()), mimetype="application/pdf",
                     as_attachment=True, download_name="HandBeat_final_report.pdf")


@app.get("/api/final/participants.csv")
def participants_csv():
    """참가자 한 명이 한 행. aggregate_and_correlate.py에 그대로 넣을 수 있다.
    촬영 거리가 달라도 비교할 수 있도록 모두 cm, cm^2 단위다."""
    return csv_file(pd.DataFrame(report.table_rows(people_or_404()), columns=[
        "participant_id", "hand_size_cm", "n_hits", "n_hits_used",
        "mean_X_cm", "mean_Y_cm", "sd_X_cm", "sd_Y_cm", "var_X", "var_Y"]), "participants.csv")


@app.get("/api/final/hits.csv")
def all_hits_csv():
    return csv_file(pd.DataFrame([
        {"participant_id": p["participant_id"], "hand_size_cm": p["hand_size_cm"], "hit": i + 1,
         "video_time_s": h["video_time_s"], "X_cm": h["X"] * p["stats"]["cm_per_px"],
         "Y_cm": h["Y"] * p["stats"]["cm_per_px"], "used": h["used"]}
        for p in people_or_404() for i, h in enumerate(p["hits"])]), "all_hits.csv")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=True)
