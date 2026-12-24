"""本地网页后端：python -m uvicorn counselor.server:app --port 8765"""
import json
import os
import tempfile
import time
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from .config import USERS_DIR, WEB_DIR, load_config
from .llm import LLM
from .memory import STAGES, UserStore, _safe_name
from .psychagent import PitfallStore, SkillTreeStore
from .session import Counselor, Indexes
from .timing import log_event

app = FastAPI(title="咨询师 A")
_counselor: Counselor | None = None
_voice = None


@app.middleware("http")
async def _timing(request: Request, call_next):
    """每个 POST /api/* 记端到端耗时（含模型调用），控制台 + data/timing.log。"""
    t0 = time.perf_counter()
    resp = await call_next(request)
    # /stream 端点在生成器结束时自己记完整耗时（中间件只能量到响应头返回）
    if request.method == "POST" and request.url.path.startswith("/api/") and not request.url.path.endswith("/stream"):
        log_event("http", path=request.url.path, status=resp.status_code,
                  ms=round((time.perf_counter() - t0) * 1000))
    return resp


def voice():
    global _voice
    if _voice is None:
        from .voice import Voice
        cfg = load_config()
        if not cfg["api_key"]:
            raise HTTPException(400, "没有找到 API Key")
        _voice = Voice(cfg)
    return _voice


def counselor() -> Counselor:
    global _counselor
    if _counselor is None:
        cfg = load_config()
        try:
            llm = LLM(cfg)
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        _counselor = Counselor(llm, cfg, Indexes(cfg=cfg, llm=llm))
    return _counselor


class UserReq(BaseModel):
    user: str


class TurnReq(BaseModel):
    user: str
    text: str
    voice_cues: dict | None = None    # 语音通话时浏览器算出的声音线索：{"summary": str, "metrics": {...}}
    visual_cues: dict | None = None   # 视频通话时浏览器端侧算出的视觉线索：{"summary": str, "metrics": {...}}


class ProfileReq(BaseModel):
    user: str
    profile: dict


def _call(fn, *args):
    try:
        return fn(*args)
    except HTTPException:
        raise
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.get("/api/stages")
def stages():
    return {"stages": STAGES}


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/avatar-lab")
def avatar_lab():
    return FileResponse(WEB_DIR / "avatar_lab.html")


@app.get("/voice_samples/{name}")
def voice_sample(name: str):
    root = (WEB_DIR / "voice_samples").resolve()
    p = (root / name).resolve()
    if p.parent != root or not p.is_file():
        raise HTTPException(404, "没有这个文件")
    return FileResponse(p, media_type="audio/mpeg")


_VENDOR_MIME = {
    ".js": "application/javascript",
    ".mjs": "application/javascript",
    ".wasm": "application/wasm",
    ".task": "application/octet-stream",
    ".fbx": "application/octet-stream",
    ".vrma": "application/octet-stream",
    ".json": "application/json",
}


@app.get("/avatars/{name}")
def avatar(name: str):
    p = (WEB_DIR / "avatars" / name).resolve()
    if p.parent != (WEB_DIR / "avatars").resolve() or not p.is_file():
        raise HTTPException(404, "没有这个文件")
    if p.suffix.lower() == ".vrm":
        return FileResponse(p, media_type="application/octet-stream", headers={"Cache-Control": "no-cache"})
    return FileResponse(p)


@app.get("/js/{name}")
def web_js(name: str):
    root = (WEB_DIR / "js").resolve()
    p = (root / name).resolve()
    if p.parent != root or not p.is_file():
        raise HTTPException(404, "没有这个文件")
    return FileResponse(p, media_type="application/javascript", headers={"Cache-Control": "no-cache"})


@app.get("/vendor/{subpath:path}")
def web_vendor(subpath: str):
    root = (WEB_DIR / "vendor").resolve()
    p = (root / subpath).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise HTTPException(404, "没有这个文件")
    mt = _VENDOR_MIME.get(p.suffix.lower())
    return FileResponse(p, media_type=mt) if mt else FileResponse(p)


@app.get("/api/avatar/status")
def avatar_status():
    vrm = WEB_DIR / "avatars" / "counselor.vrm"
    return {
        "has_vrm": vrm.is_file(),
        "vrm_url": "/avatars/counselor.vrm",
        "vrm_mtime": int(vrm.stat().st_mtime) if vrm.is_file() else None,
        "has_three": (WEB_DIR / "vendor" / "three" / "three-vrm.module.min.js").is_file(),
        "has_mediapipe": (WEB_DIR / "vendor" / "mediapipe" / "face_landmarker.task").is_file(),
    }


@app.post("/api/avatar/vrm")
async def upload_vrm(request: Request):
    data = await request.body()
    if not (1024 <= len(data) <= 100 * 1024 * 1024) or data[:4] != b"glTF":
        raise HTTPException(400, "无效的 .vrm 模型文件")
    avatars_dir = WEB_DIR / "avatars"
    avatars_dir.mkdir(parents=True, exist_ok=True)
    target = avatars_dir / "counselor.vrm"
    fd, tmp = tempfile.mkstemp(prefix=".vrm_", suffix=".tmp", dir=avatars_dir)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, target)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return {"ok": True, "size": len(data)}


@app.post("/api/start")
def start(req: UserReq):
    return _call(counselor().start, req.user)


@app.post("/api/turn")
def turn(req: TurnReq):
    if not req.text.strip():
        raise HTTPException(400, "消息不能为空")
    return _call(counselor().turn, req.user, req.text, "", req.voice_cues, req.visual_cues)


# ---------- 流式版本（打字聊天 / 语音通话） ----------
class TurnStreamReq(BaseModel):
    user: str
    text: str
    voice_cues: dict | None = None
    visual_cues: dict | None = None
    want_audio: bool = True         # 打字且没开自动朗读时传 false，省掉 TTS
    voice: str | None = None
    speed: str | None = None
    style: str | None = None


class StartStreamReq(BaseModel):
    user: str
    want_audio: bool = True
    voice: str | None = None
    speed: str | None = None
    style: str | None = None


def _sse(gen, path: str):
    """把事件字典包成 SSE。流中途出错没法再改状态码，发 error 事件由前端提示。"""
    def wrap():
        t0 = time.perf_counter()
        try:
            for ev in gen:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': f'{type(e).__name__}: {e}'}, ensure_ascii=False)}\n\n"
        log_event("http", path=path, status=200, ms=round((time.perf_counter() - t0) * 1000), stream=True)
    return StreamingResponse(wrap(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/turn/stream")
def turn_stream(req: TurnStreamReq):
    if not req.text.strip():
        raise HTTPException(400, "消息不能为空")
    c = counselor()
    v = voice() if req.want_audio else None
    opts = {"voice": req.voice, "speed": req.speed, "style": req.style}
    return _sse(c.turn_stream(req.user, req.text, "", req.voice_cues, req.visual_cues,
                              voice=v, tts_opts=opts, want_audio=req.want_audio), "/api/turn/stream")


@app.post("/api/start/stream")
def start_stream(req: StartStreamReq):
    c = counselor()
    v = voice() if req.want_audio else None
    opts = {"voice": req.voice, "speed": req.speed, "style": req.style}
    return _sse(c.start_stream(req.user, voice=v, tts_opts=opts, want_audio=req.want_audio), "/api/start/stream")


@app.post("/api/end")
def end(req: UserReq):
    return _call(counselor().end, req.user)


@app.post("/api/pregen")
def pregen(req: UserReq):
    """结束会谈后前端后台调用：预生成下次议程，不阻塞小结展示。"""
    return _call(counselor().pregen_next, req.user)


@app.get("/api/memory/{user}")
def memory(user: str):
    store = UserStore(user)
    state = store.state()
    sessions = [store.session(i) for i in range(1, state["sessions_done"] + 1)]
    active = store.session(state["active_session"]) if state["active_session"] else None
    tree_store = SkillTreeStore(store.dir)
    pit_store = PitfallStore(store.dir)
    return {"state": state, "stage": STAGES[state["stage_index"]], "profile": store.profile(), "plan": store.plan(),
            "evolved_skills_tree": tree_store.as_hierarchy(),
            "evolved_skills_count": len(tree_store.load()),
            "pitfalls": pit_store.load(),
            "pitfalls_count": len(pit_store.load()),
            "sessions": [{"session_number": s["session_number"], "stage": s["stage"],
                          "theory": s["agenda"].get("theory_select"), "title": s["agenda"].get("stage_title"),
                          "summary": s.get("summary")} for s in sessions if s],
            "active": active}


class TTSReq(BaseModel):
    text: str
    hotline: bool = False
    voice: str | None = None
    speed: str | None = None        # slow / normal / fast
    style: str | None = None        # natural / mature / elder / soft


@app.post("/api/voice/asr")
async def voice_asr(request: Request, sr: int = 16000):
    """请求体就是 wav 音频本身（浏览器录音后编码成 16kHz 单声道 wav）。"""
    wav = await request.body()
    if len(wav) < 1000:
        return {"text": ""}
    return _call(voice().asr, wav, sr)


@app.post("/api/voice/tts")
def voice_tts(req: TTSReq):
    from .voice import SPOKEN_HOTLINE
    text = req.text + ("\n" + SPOKEN_HOTLINE if req.hotline else "")
    return Response(_call(voice().tts, text, req.voice, req.speed, req.style), media_type="audio/wav")


@app.get("/api/options")
def options():
    """设置页需要的选项（音色列表等）。"""
    cfg = load_config()
    return {"voices": cfg["tts_voices"], "default_voice": cfg["tts_voice"]}


@app.get("/api/users")
def users():
    """这台电脑上已有的代号（本地单人使用），按最近会谈时间排序，给欢迎页做"继续之前的代号"。"""
    out = []
    if USERS_DIR.exists():
        for d in USERS_DIR.iterdir():
            sp = d / "state.json"
            if sp.is_file():
                st = json.loads(sp.read_text(encoding="utf-8"))
                out.append({"user": d.name, "sessions_done": st["sessions_done"], "active": bool(st["active_session"]),
                            "mtime": max(p.stat().st_mtime for p in d.rglob("*.json"))})
    return {"users": sorted(out, key=lambda u: -u["mtime"])}


@app.get("/api/peek/{user}")
def peek(user: str):
    """欢迎页输入代号时用：只读、不创建文件夹，看是不是老用户。"""
    try:
        d = USERS_DIR / _safe_name(user)
    except ValueError:
        return {"exists": False}
    if not (d / "state.json").exists():
        return {"exists": False}
    store = UserStore(user)
    st = store.state()
    last = store.last_finished_session()
    return {"exists": True, "sessions_done": st["sessions_done"], "active": bool(st["active_session"]),
            "stage_index": st["stage_index"], "stage": STAGES[st["stage_index"]],
            "last_title": last["agenda"].get("stage_title") if last else None,
            "last_ended": last.get("ended_at") if last else None}


# ---------- 我的记录（来访者自己看的板块） ----------
class MoodReq(BaseModel):
    user: str
    session_number: int
    phase: str                  # before / after
    value: int


class HomeworkReq(BaseModel):
    user: str
    session_number: int
    index: int
    done: bool


class JournalReq(BaseModel):
    user: str
    text: str = ""
    id: str | None = None       # 删除时用


class MBCReq(BaseModel):
    user: str
    enabled: bool


@app.post("/api/records/mbc-consent")
def save_mbc_consent(req: MBCReq):
    store = UserStore(req.user)
    rec = store.records()
    rec["share_mbc"] = bool(req.enabled)
    store.save_records(rec)
    return {"ok": True, "share_mbc": rec["share_mbc"]}


@app.get("/api/records/{user}")
def records(user: str):
    store = UserStore(user)
    st, rec, prof = store.state(), store.records(), store.profile()
    n = st["active_session"] or st["sessions_done"]
    sessions = []
    for i in range(1, n + 1):
        s = store.session(i)
        if not s:
            continue
        summ = s.get("summary") or {}
        hw = summ.get("homework") or []
        sessions.append({
            "session_number": i, "status": s.get("status"), "started_at": s.get("started_at"), "ended_at": s.get("ended_at"),
            "duration_minutes": s.get("duration_minutes"),
            "stage": s.get("stage"), "theory": s["agenda"].get("theory_select"), "title": s["agenda"].get("stage_title"),
            "abstract": summ.get("session_summary_abstract"), "turns": sum(1 for t in s["transcript"] if t["role"] == "client"),
            "homework": [{"text": h, "done": bool(rec["homework_done"].get(f"{i}-{k}"))} for k, h in enumerate(hw)],
            "mood": rec["moods"].get(str(i), {}),
            "transcript": [{"role": t["role"], "text": t["text"], "time": t.get("time")} for t in s["transcript"]]})
    return {"stage_index": st["stage_index"], "stages": STAGES, "sessions_done": st["sessions_done"],
            "active_session": st["active_session"], "plan": store.plan(),
            "profile": {"main_problem": prof.get("main_problem"), "core_demands": prof.get("core_demands"),
                        "core_beliefs": prof.get("core_beliefs", []), "special_situations": prof.get("special_situations", [])},
            "sessions": sessions, "journal": rec["journal"], "share_mbc": bool(rec.get("share_mbc", False))}


@app.post("/api/records/mood")
def save_mood(req: MoodReq):
    if req.phase not in ("before", "after") or not 0 <= req.value <= 10:
        raise HTTPException(400, "心情分数要在 0 到 10 之间")
    store = UserStore(req.user)
    rec = store.records()
    rec["moods"].setdefault(str(req.session_number), {})[req.phase] = req.value
    store.save_records(rec)
    return {"ok": True}


@app.post("/api/records/homework")
def save_homework(req: HomeworkReq):
    store = UserStore(req.user)
    rec = store.records()
    key = f"{req.session_number}-{req.index}"
    if req.done:
        rec["homework_done"][key] = True
    else:
        rec["homework_done"].pop(key, None)
    store.save_records(rec)
    return {"ok": True}


@app.post("/api/records/journal")
def add_journal(req: JournalReq):
    text = req.text.strip()[:2000]
    if not text:
        raise HTTPException(400, "内容不能为空")
    from datetime import datetime
    import uuid
    store = UserStore(req.user)
    rec = store.records()
    item = {"id": uuid.uuid4().hex[:10], "time": datetime.now().isoformat(timespec="seconds"), "text": text}
    rec["journal"].insert(0, item)
    store.save_records(rec)
    return item


@app.post("/api/records/journal/delete")
def delete_journal(req: JournalReq):
    store = UserStore(req.user)
    rec = store.records()
    rec["journal"] = [j for j in rec["journal"] if j["id"] != req.id]
    store.save_records(rec)
    return {"ok": True}


@app.get("/api/export/{user}")
def export(user: str):
    """导出这个代号的全部记录（档案、计划、每次会谈的逐字稿和总结）。"""
    store = UserStore(user)
    st = store.state()
    n = st["active_session"] or st["sessions_done"]
    data = {"user": user, "state": st, "profile": store.profile(), "plan": store.plan(),
            "evolved_skills": SkillTreeStore(store.dir).load(),
            "pitfalls": PitfallStore(store.dir).load(),
            "sessions": [store.session(i) for i in range(1, n + 1)], "my_records": store.records()}
    return Response(json.dumps(data, ensure_ascii=False, indent=1), media_type="application/json",
                    headers={"Content-Disposition": "attachment; filename*=UTF-8''counselor_export.json"})


@app.put("/api/memory/profile")
def save_profile(req: ProfileReq):
    UserStore(req.user).save_profile(req.profile)
    return {"ok": True}
