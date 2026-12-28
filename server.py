"""Local ECGInspect service. Run python server.py, then open http://127.0.0.1:8765/."""
import hashlib
import threading
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Path as Param, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from adaptive_demo import render as adaptive_page
from wave_infer import symmetric
from wave_features import encode
from transfer_model import adapt
from risk_model import report as risk_report
from risk_demo import build as risk_page
from deep_demo import build as deep_page
from ood_model import profile as ood_profile
from guard_model import assess
from ood_demo import build as ood_page
from multi_model import explain as multi_scores
from multi_demo import build as multi_page
from robust_demo import build as robust_page
from robust_model import explain as robust_scores
from isolated_model import explain as isolated_scores
from count_calibration import preview as calibration_preview
import numpy as np
from inference import MAX_DATA, MAX_HEADER, InvalidRecord, analyze, identify
from prepare import ROOT, DATA, STEP, DIGEST, DEMO_IDS
from scheduling import InvalidPlan, present
from storage import Conflict, Library, Missing

from rank_live import explain as rank_scores
from rank_demo import build as rank_page
from cost_demo import build as cost_page
from cost_swap import explain as cost_scores
from joint_planner import priorities
from closing_demo import build as final_page
from functools import lru_cache

PORT = 8765
VERSION = "1.0.0"
WEB = ROOT / "web"
Index = Annotated[int,Param(ge=0,lt=180)]
RecordId = Annotated[int,Param(ge=1,le=2147483647)]


class Preview(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True)
    ids: list[Annotated[int,Field(ge=1,le=2147483647)]] = Field(min_length=2,max_length=48)
    budget: int = Field(ge=2,le=8640)
    neural: bool = False


class Schedule(Preview):
    policy: Literal["fixed","bounded","free","protected"]
    token: str = Field(pattern=r"^[0-9a-f]{64}$")


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True)
    revision: int = Field(ge=0)
    beats: list[int] = Field(max_length=100)
    done: bool
    note: str = Field(default="",max_length=300)


def make_app(filename=None, port=PORT):
    api = FastAPI(title="ECGInspect Local",version=VERSION,docs_url=None,redoc_url=None)
    store = Library(filename or ROOT/"runtime"/"library.sqlite3")
    guard = threading.Lock()

    @api.middleware("http")
    async def local(request: Request, call_next):
        host = request.headers.get("host","")
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return JSONResponse({"detail":"请使用本机地址"},400)
        if request.method not in ("GET","HEAD"):
            origin = request.headers.get("origin")
            if (origin and origin!="http://"+host) or request.headers.get("x-ecginspect")!="studio":
                return JSONResponse({"detail":"请从本地工作台提交"},403)
            size = request.headers.get("content-length","")
            limit = MAX_DATA+MAX_HEADER+8192 if request.url.path=="/api/import" else 16384
            if not size.isdecimal() or len(size)>10 or int(size)>limit:
                return JSONResponse({"detail":"请检查文件大小"},413)
        response=await call_next(request)
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Frame-Options"]="DENY"
        return response

    @api.exception_handler(InvalidRecord)
    @api.exception_handler(InvalidPlan)
    async def bad_record(request,exc):
        return JSONResponse({"detail":str(exc)},422)

    @api.exception_handler(Missing)
    async def absent(request,exc):
        return JSONResponse({"detail":"记录或片段不存在"},404)

    @api.exception_handler(Conflict)
    async def conflict(request,exc):
        return JSONResponse({"detail":"其他窗口已更新本段，请保留你的修改内容并刷新后核对"},409)

    @api.get("/")
    def studio():
        return FileResponse(WEB/"studio.html")

    @api.get("/results")
    def results_page():
        return HTMLResponse(final_page())

    @api.get("/cost")
    def cost_replay():
        return HTMLResponse(cost_page())

    @api.get("/api/records/{rid}/cost-scores")
    def cost_record(rid:RecordId):
        with guard:
            return cost_scores(*model_input(rid))

    @api.get("/ranking")
    def rank_replay():
        return HTMLResponse(rank_page())

    @api.get("/api/records/{rid}/rank-scores")
    def rank_record(rid:RecordId):
        with guard:
            return rank_scores(*model_input(rid))

    @api.get("/robust")
    def robust_replay():
        return HTMLResponse(robust_page())

    @api.get("/multi")
    def multi_replay():
        return HTMLResponse(multi_page())

    @api.get("/ood")
    def ood_replay():
        return HTMLResponse(ood_page())

    @api.get("/deep")
    def deep_replay():
        return HTMLResponse(deep_page())

    @api.get("/risk")
    def risk_replay():
        return HTMLResponse(risk_page())

    @api.get("/studio.js")
    def script():
        return FileResponse(WEB/"studio.js",media_type="application/javascript")

    @api.get("/schedule.js")
    def schedule_script():
        return FileResponse(WEB/"schedule.js",media_type="application/javascript")

    @api.get("/studio.css")
    def styles():
        return FileResponse(WEB/"studio.css",media_type="text/css")

    @api.get("/adaptive")
    def adaptive():
        return HTMLResponse(adaptive_page())

    @api.get("/experiment")
    def experiment():
        demo=ROOT/"ECGInspect-Batch.html"
        if not demo.is_file():
            raise HTTPException(404,"请先运行 build.py 生成实验包")
        return FileResponse(demo,media_type="text/html")

    @api.get("/api/records")
    def records():
        return store.records()

    @api.get("/api/health")
    def health():
        return {"service":"ECGInspect", "version":api.version}

    def ingest(stem,header,wave):
        digest,clean,fs,size,known=identify(header,wave,stem)
        with guard:
            found=store.lookup(digest)
            if found is not None:
                return {"id":found,"reused":True}
            meta,signal=analyze(clean,wave,fs,size,known)
            return {"id":store.store(digest,stem,meta,signal),"reused":False}

    @api.post("/api/import")
    def upload(header:UploadFile, wave:UploadFile):
        h,d = header.filename or "",wave.filename or ""
        if not h.endswith(".hea") or d!=h[:-4]+".dat":
            raise InvalidRecord("请选择同名的 .hea 和 .dat 文件")
        return ingest(h[:-4],header.file.read(MAX_HEADER+1),wave.file.read(MAX_DATA+1))

    @api.post("/api/sample")
    def sample():
        return sample_by_id("105")

    @api.post("/api/sample/{name}")
    def sample_by_id(name:str):
        if name not in DEMO_IDS:
            raise HTTPException(404,"样例不存在")
        files = []
        for ext in (".hea",".dat"):
            path = DATA/(name+ext)
            if not path.is_file():
                raise HTTPException(404,"未找到公开样例，请运行 prepare.py --batch-samples")
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != DIGEST[path.name]:
                raise InvalidRecord("公开样例校验失败，请核对原始信号文件")
            files.append(content)
        return ingest(name,*files)

    @lru_cache(maxsize=64)
    def count_scores(rid):
        # Immutable waveform and original markers only. Revisions affect eligibility in the transaction.
        with guard:
            return priorities(*model_input(rid))

    def scheduling_request(plan):
        args = plan.model_dump()
        if args.pop("neural"):
            args["predictions"] = {rid:count_scores(rid) for rid in set(plan.ids)}
        return store.schedule(**args)

    @api.post("/api/schedules/preview")
    def preview(plan:Preview):
        return scheduling_request(plan)

    @api.post("/api/schedules")
    def commit(plan:Schedule):
        return scheduling_request(plan)

    @api.get("/api/schedules")
    def schedules():
        return store.schedules()

    @api.get("/api/schedules/{sid}")
    def schedule(sid:RecordId,order:str="score"):
        return present(store.schedules(sid),order)

    @api.get("/api/schedules/{sid}/export")
    def schedule_export(sid:RecordId,order:str="score"):
        return JSONResponse(present(store.schedules(sid),order),headers={
            "Content-Disposition":f'attachment; filename="ECGInspect-schedule-{sid}.json"'})

    @api.get("/api/records/{rid}")
    def record(rid:RecordId):
        return store.record(rid)

    @api.get("/api/records/{rid}/windows/{index}")
    def window(rid:RecordId,index:Index):
        raw=store.window(rid,index)
        return Response(raw,media_type="application/octet-stream")

    def model_input(rid):
        rows, raw = store.signal_input(rid)
        peaks = [np.array([p for row in rows for p in row[key]], dtype=int)
                 for key in ("primary","secondary")]
        signal = np.frombuffer(raw,dtype="<f4")
        return encode(signal, *peaks, len(rows)), signal

    @api.get("/api/records/{rid}/isolated-scores")
    def isolated_record(rid:RecordId):
        with guard:
            return isolated_scores(*model_input(rid))

    @api.get("/api/records/{rid}/robust-scores")
    def robust_record(rid:RecordId):
        with guard:
            return robust_scores(*model_input(rid))

    @api.get("/api/records/{rid}/multi-scores")
    def multi_record(rid:RecordId):
        with guard:
            channels, signal = model_input(rid)
            return multi_scores(channels, signal)

    @api.get("/api/records/{rid}/deep-scores")
    def deep_scores(rid:RecordId):
        with guard:
            channels, signal = model_input(rid)
        result = assess(channels,signal)
        return dict(cut=ood_profile()["cut"], **{k:v.tolist() for k,v in result.items()})

    @api.get("/api/records/{rid}/wave-scores")
    def wave_scores(rid:RecordId):
        with guard:
            channels, _ = model_input(rid)
            bins = symmetric(channels)
            scores = bins.sum((1,2)).astype(float)
            adjusted, info = adapt(channels, scores)
            return {"model":"wave-v1", "bins":bins.tolist(), "calibration":calibration_preview(bins),
                    "risk":risk_report(channels,scores),
                    "transfer":dict(info, windows=adjusted.tolist(), total=float(adjusted.sum()))}

    @api.put("/api/records/{rid}/windows/{index}")
    def save(rid:RecordId,index:Index,edit:Edit):
        try:
            return store.save(rid,index,**edit.model_dump())
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc

    @api.get("/api/records/{rid}/export")
    def export(rid:RecordId):
        data=store.record(rid,history=True)
        data["format"]="ECGInspect.review.v1"
        data["coordinates"]="Absolute zero-based sample index at 360 Hz"
        data["window_samples"]=STEP
        data["current_beats"]=[b for row in data["segments"]
                               for b in data["states"].get(row["index"],{}).get("beats",row["primary"])]
        return JSONResponse(data,headers={"Content-Disposition":f'attachment; filename="ECGInspect-{rid}.json"'})

    return api


def start(open_browser=False,port=PORT):
    import json
    import webbrowser
    from urllib.request import build_opener, ProxyHandler

    url = f"http://127.0.0.1:{port}/"
    if open_browser:
        try:
            with build_opener(ProxyHandler({})).open(url+"api/health", timeout=1) as r:
                health = json.loads(r.read(512))
        except (OSError, ValueError):
            health = None
        if isinstance(health, dict) and health.get("service") == "ECGInspect":
            if health.get("version",VERSION) != VERSION and port < PORT+10:
                return start(True, port+1)
            webbrowser.open(url)
            return
    server = uvicorn.Server(uvicorn.Config(make_app(port=port),host="127.0.0.1",port=port,access_log=False))
    if open_browser:
        def launch():
            import time
            for _ in range(100):
                if server.started:
                    webbrowser.open(url)
                    return
                time.sleep(0.1)
        threading.Thread(target=launch,daemon=True).start()
    server.run()


if __name__ == "__main__":
    import sys
    start("--open" in sys.argv, PORT+1 if "--alternate" in sys.argv else PORT)
