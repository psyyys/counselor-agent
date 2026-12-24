"""离线测试：用假模型跑通 开始 → 两轮对话（含一次督导退回、一次危机词）→ 结束。"""
import json

import pytest

from counselor import session as S
from counselor.build_index import parse_counselor_turn
from counselor.config import DEFAULTS
from counselor.llm import FakeLLM, parse_json
from counselor.memory import STAGES, UserStore, empty_profile
from counselor.retrieval import BM25Index, tokenize
from counselor.safety import precheck


def make_indexes():
    ex = [{"case": "1", "session": 1, "turn": 0, "stage": STAGES[0], "position": "开场", "client": "（会谈开始）",
           "assessment": "初次见面", "client_state": "紧张", "skill": "32:共情", "strategy": "欢迎", "reply": "你好，欢迎你来。"},
          {"case": "1", "session": 1, "turn": 4, "stage": STAGES[0], "position": "中段", "client": "我最近总是睡不着，很焦虑",
           "assessment": "睡眠问题", "client_state": "焦虑", "skill": "68202:开放式提问", "strategy": "了解情境", "reply": "能说说最近一次睡不着时的情况吗？"}]
    sk = [{"skill_id": "68202", "name": "开放式提问", "description": "邀请来访者讲述", "when_to_use": "收集资料",
           "trigger": "初次会谈", "meta": "会谈技术", "stages": [STAGES[0]]}]
    ix = S.Indexes.__new__(S.Indexes)
    ix.exemplars = BM25Index(ex, [e["client"] for e in ex])
    ix.skills = BM25Index(sk, [s["name"] + s["description"] for s in sk])
    ix.manuals = None
    return ix


def fake_handler():
    state = {"main": 0}

    def handler(model, messages, json_mode):
        sys = messages[0]["content"]
        if "临床督导。请审查" in sys:
            reply = messages[-1]["content"].split("【待审查的咨询师回复】")[1]
            ok = "第二版" in reply or "欢迎" in reply or "安全" in reply
            return json.dumps({"pass": ok, "failed": [] if ok else ["B6：过早给建议"], "advice": "先多了解情况"}, ensure_ascii=False)
        if "会谈写总结" in sys:
            return json.dumps({"session_summary_abstract": "来访者谈到失眠。", "goal_assessment": {},
                               "client_state_analysis": {}, "homework": ["情绪记录"],
                               "progress": {"advance_stage": True, "reason": "初始评估完成"}}, ensure_ascii=False)
        if "档案管理员" in sys:
            p = empty_profile()
            p["main_problem"] = "失眠、焦虑"
            return json.dumps(p, ensure_ascii=False)
        if "疗程规划者" in sys:
            return json.dumps({"total_sessions": 6, "stages": [], "sessions": []}, ensure_ascii=False)
        if "做准备" in sys and "议程" in sys:
            return json.dumps({"theory_select": "CBT", "theory_reason": "测试", "stage_title": "核心认知干预",
                               "objective": ["识别自动思维"], "manual_queries_en": ["automatic thoughts"]}, ensure_ascii=False)
        state["main"] += 1
        last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if "没有通过督导审查" in last:
            body = "第二版：听起来这段时间睡不好让你很难受。最近一次是什么情况？"
        elif "不想活" in last:
            body = "谢谢你愿意告诉我，我很关心你的安全。你现在有伤害自己的打算吗？"
        elif "会谈开始" in last:
            body = "你好，欢迎你来。我可以怎么称呼你？"
        else:
            body = "你应该早点睡觉。"
        risk = "高" if "不想活" in last else "无"
        return f"<think><assessment>a</assessment><client_state>c</client_state><skill>68202:开放式提问</skill><strategy>s</strategy><risk>{risk}</risk></think>{body}"
    return handler


@pytest.fixture
def counselor(tmp_path):
    llm = FakeLLM(fake_handler())
    return S.Counselor(llm, dict(DEFAULTS), make_indexes(), users_root=tmp_path), llm, tmp_path


def test_full_session(counselor):
    c, llm, root = counselor
    r = c.start("测试者")
    assert r["first"]["reply"].startswith("你好")
    assert r["session"]["agenda"]["theory_select"] == "CBT"
    assert r["session"]["agenda"]["skills"][0]["skill_id"] == "68202"

    # 第一版是说教，督导退回 → 第二版通过
    t1 = c.turn("测试者", "我最近总是睡不着，很焦虑")
    assert len(t1["inspector"]["attempts"]) == 2
    assert t1["reply"].startswith("第二版")
    assert t1["inspector"]["exemplars"]

    # 危机词：附热线
    t2 = c.turn("测试者", "有时候觉得不想活了")
    assert t2["inspector"]["crisis_words"]
    assert "12356" in t2["hotline"] and "12356" not in t2["reply"]
    # 热线不进模型看到的历史
    assert all("12356" not in m["content"] for m in c._history_messages(UserStore("测试者", root).session(1)))

    e = c.end("测试者")
    assert e["stage_advanced"] and e["next_stage"] == STAGES[1]
    store = UserStore("测试者", root)
    assert store.profile()["main_problem"] == "失眠、焦虑"
    assert store.plan()["total_sessions"] == 6
    st = store.state()
    assert (st["sessions_done"], st["stage_index"], st["active_session"]) == (1, 1, None)
    assert "next_agenda" not in st                       # 预生成不再占结束流程
    assert c.pregen_next("测试者")["ok"]                  # 后台触发后才写入
    st = store.state()
    assert st["next_agenda"]["for_session"] == 2 and st["next_agenda"]["stage"] == STAGES[1]
    sess = store.session(1)
    assert sess["status"] == "done" and sess["flags"]


def test_voice_cues_reach_prompt_and_critic(counselor):
    c, llm, root = counselor
    c.start("声音测试")
    cues = {"summary": "这句比你本次平均慢了约 35%，中间有 2 次超过 1 秒的停顿", "metrics": {"rate": 2.1}}
    t = c.turn("声音测试", "我最近总是睡不着，很焦虑", voice_cues=cues)
    main_calls = [x for x in llm.calls if "认知行为流派的心理咨询师" in x["messages"][0]["content"]]
    sys_all = "\n".join(m["content"] for m in main_calls[-1]["messages"] if m["role"] == "system")
    assert "停顿" in sys_all and "不要据此给来访者下情绪结论" in sys_all
    critic_calls = [x for x in llm.calls if "临床督导。请审查" in x["messages"][0]["content"]]
    assert "声音线索" in critic_calls[-1]["messages"][-1]["content"]
    assert t["inspector"]["voice_cues"]["summary"].startswith("这句比你")
    client_entry = [x for x in UserStore("声音测试", root).session(1)["transcript"] if x["role"] == "client"][-1]
    assert client_entry["voice_cues"]["metrics"] == {"rate": 2.1}
    # 打字（没有声音线索）时提示词里不出现
    c.turn("声音测试", "嗯")
    main_calls = [x for x in llm.calls if "认知行为流派的心理咨询师" in x["messages"][0]["content"]]
    sys_all = "\n".join(m["content"] for m in main_calls[-1]["messages"] if m["role"] == "system")
    assert "声音线索" not in sys_all


def test_code_check_rejects_two_questions(counselor):
    c, _, _ = counselor
    v = c._critique({"agenda": {}, "stage": STAGES[0], "transcript": []}, {"reply": "你好吗？你睡得怎样？", "strategy": ""})
    assert not v["pass"] and v["by"] == "code"


def test_parse_reply_without_think_tags():
    # DeepSeek 接口会吞掉 <think></think>，只留内部字段
    raw = "<assessment>初次见面</assessment><client_state>紧张</client_state><skill>32:共情</skill><strategy>欢迎</strategy><risk>无</risk>你好，欢迎你来。"
    r = S.parse_reply(raw)
    assert r["reply"] == "你好，欢迎你来。" and r["assessment"] == "初次见面" and r["risk"] == "无"
    assert S.parse_reply("<think><risk>低</risk></think>好的")["reply"] == "好的"
    assert S.parse_reply("<risk>低</risk>\n<reply>嗯，我在听。</reply>")["reply"] == "嗯，我在听。"
    assert S.parse_reply("<risk>低</risk>")["reply"] == ""


def test_records_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from counselor import server
    monkeypatch.setattr(UserStore.__init__, "__defaults__", (tmp_path,))
    store = UserStore("记录测试", tmp_path)
    store.save_state({"sessions_done": 1, "stage_index": 0, "active_session": None})
    store.save_session({"session_number": 1, "stage": STAGES[0], "agenda": {"theory_select": "CBT", "stage_title": "初始评估"},
                        "transcript": [{"role": "client", "text": "你好"}], "summary": {"homework": ["情绪记录"]}, "status": "done"})
    c = TestClient(server.app)
    assert c.post("/api/records/mood", json={"user": "记录测试", "session_number": 1, "phase": "before", "value": 4}).status_code == 200
    assert c.post("/api/records/mood", json={"user": "记录测试", "session_number": 1, "phase": "after", "value": 11}).status_code == 400
    c.post("/api/records/homework", json={"user": "记录测试", "session_number": 1, "index": 0, "done": True})
    item = c.post("/api/records/journal", json={"user": "记录测试", "text": "今天睡得好一点"}).json()
    r = c.get("/api/records/记录测试").json()
    s = r["sessions"][0]
    assert s["mood"] == {"before": 4} and s["homework"] == [{"text": "情绪记录", "done": True}] and s["turns"] == 1
    assert r["journal"][0]["text"] == "今天睡得好一点"
    c.post("/api/records/journal/delete", json={"user": "记录测试", "id": item["id"]})
    assert c.get("/api/records/记录测试").json()["journal"] == []


def test_page_has_no_duplicate_ids():
    # 曾经图标 <symbol id="user"> 和代号输入框重名，$("#user") 取到图标，打字输入的代号读不到
    import collections
    import re
    from counselor.config import WEB_DIR
    ids = re.findall(r'\bid="([^"]+)"', (WEB_DIR / "index.html").read_text(encoding="utf-8"))
    assert [k for k, v in collections.Counter(ids).items() if v > 1] == []


def test_clean_for_speech():
    from counselor.voice import clean_for_speech
    assert clean_for_speech("**重点**\n- 第一条\n\n\n- 第二条") == "重点\n第一条\n第二条"


def test_eval_formatting():
    from experiments.judge import format_dialogue, format_profile
    d = format_dialogue([{"role": "Counselor", "text": "<think>x</think>你好"}, {"role": "client", "text": "嗯"}])
    assert d == "counselor: 你好\nclient: 嗯"
    p = format_profile({"core_beliefs": ["我不行"], "static_traits": {"name": "A"}})
    assert p["core_brief"] == ["我不行"] and p["static_traits"]["name"] == "A"


def test_helpers():
    assert "睡不" in tokenize("我睡不着") and "anxiety" in tokenize("Anxiety and sleep")
    assert precheck("我真的不想活了") and not precheck("今天天气不错")
    t = parse_counselor_turn("<think><assessment>评估</assessment><strategy>策略</strategy></think>你好")
    assert t["assessment"] == "评估" and t["reply"] == "你好"
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}


# ---------- 流式 ----------
class FakeVoice:
    def __init__(self):
        self.calls = []

    def tts(self, text, voice=None, speed=None, style=None):
        self.calls.append(text)
        return b"RIFF" + text.encode("utf-8")


def audio_texts(events):
    import base64
    return [base64.b64decode(e["b64"])[4:].decode("utf-8") for e in events if e["type"] == "audio"]


def test_reply_stream():
    rs = S.ReplyStream()
    out = []
    for c in ["<assessment>a</assessment><risk>无</risk><reply>你好，欢迎你来。", "我可以怎么称呼你？</reply>"]:
        out.extend(rs.feed(c))
    out.extend(rs.close())
    assert out == ["你好，欢迎你来。", "我可以怎么称呼你？"]
    # 旧格式 </think>
    rs = S.ReplyStream()
    assert rs.feed("<risk>低</risk>好的") == []
    assert rs.close() == ["好的"]
    # 完全没有标记：close 兜底整段
    rs = S.ReplyStream()
    rs.feed("嗯，我在听。")
    assert rs.close() == ["嗯，我在听。"]
    # 短首句照发，短非首句并入下一句
    rs = S.ReplyStream()
    out = rs.feed("<reply>嗯。好。听起来这段时间你很难受。")
    out += rs.close()
    assert out == ["嗯。", "好。听起来这段时间你很难受。"]


def test_turn_stream_gating(counselor):
    """默认 stream_unvetted_draft=False：督导退回时，revised 前不许吐出任何 delta 或 audio。"""
    c, _, _ = counselor
    c.start("流式测试")
    fv = FakeVoice()
    events = list(c.turn_stream("流式测试", "我最近总是睡不着，很焦虑", voice=fv))
    types = [e["type"] for e in events]
    assert "revised" in types and types[-1] == "done"
    rev_idx = types.index("revised")
    # 关键不变量：被退回版本的 delta 与 audio 均不许在 revised 之前发出
    assert "delta" in types and "audio" in types
    assert types.index("delta") > rev_idx
    assert types.index("audio") > rev_idx
    done = events[-1]
    assert done["reply"].startswith("第二版") and len(done["inspector"]["attempts"]) == 2
    assert audio_texts(events) == ["第二版：听起来这段时间睡不好让你很难受。", "最近一次是什么情况？"]
    # 定稿才进逐字稿
    sess = UserStore("流式测试", c.users_root).session(1)
    assert sess["transcript"][-1]["text"] == done["reply"]


def test_turn_stream_crisis_hotline_audio(counselor):
    c, _, _ = counselor
    c.start("危机流式")
    fv = FakeVoice()
    events = list(c.turn_stream("危机流式", "有时候觉得不想活了", voice=fv))
    done = events[-1]
    assert done["inspector"]["crisis_words"] and "12356" in done["hotline"]
    from counselor.voice import SPOKEN_HOTLINE
    assert audio_texts(events)[-1] == SPOKEN_HOTLINE      # 热线最后朗读
    assert "revised" not in [e["type"] for e in events]   # “安全”版一次过审


def test_turn_stream_no_audio(counselor):
    c, _, _ = counselor
    c.start("纯文本")
    fv = FakeVoice()
    events = list(c.turn_stream("纯文本", "嗯", voice=fv, want_audio=False))
    assert not any(e["type"] == "audio" for e in events) and fv.calls == []
    assert events[-1]["type"] == "done"


def test_start_stream_and_pregen_consumed(counselor):
    c, llm, root = counselor
    events = list(c.start_stream("预生成", voice=FakeVoice()))
    assert events[0]["type"] == "session" and events[0]["resumed"] is False
    assert events[-1]["type"] == "done" and events[-1]["reply"].startswith("你好")
    c.turn("预生成", "我最近总是睡不着，很焦虑")
    c.end("预生成")
    assert c.pregen_next("预生成")["ok"]
    agenda_calls = [x for x in llm.calls if "做准备" in x["messages"][0]["content"]]
    assert len(agenda_calls) == 1                          # 后台预生成了一次
    r = c.start("预生成")                                  # 第 2 次：直接取预生成议程
    assert r["session"]["session_number"] == 2 and r["first"]["reply"].startswith("你好")
    assert len([x for x in llm.calls if "做准备" in x["messages"][0]["content"]]) == 1   # 没有再调
    assert "next_agenda" not in UserStore("预生成", root).state()


def test_sse_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from counselor import server
    llm = FakeLLM(fake_handler())
    monkeypatch.setattr(server, "_counselor", S.Counselor(llm, dict(DEFAULTS), make_indexes(), users_root=tmp_path))
    monkeypatch.setattr(server, "_voice", FakeVoice())
    client = TestClient(server.app)
    with client.stream("POST", "/api/start/stream", json={"user": "SSE", "want_audio": True}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(l[5:]) for l in r.iter_lines() if l.startswith("data:")]
    assert events[0]["type"] == "session" and events[-1]["type"] == "done"
    assert any(e["type"] == "audio" for e in events)
    with client.stream("POST", "/api/turn/stream", json={"user": "SSE", "text": "嗯", "want_audio": False}) as r:
        events = [json.loads(l[5:]) for l in r.iter_lines() if l.startswith("data:")]
    assert events[-1]["type"] == "done" and not any(e["type"] == "audio" for e in events)


def test_full_history_no_truncation(counselor):
    c, llm, root = counselor
    c.start("长会谈")
    for _ in range(11):
        c.turn("长会谈", "嗯")
    sess = UserStore("长会谈", root).session(1)
    assert len(sess["transcript"]) == 23                     # 超过旧的 20 条上限
    main_calls = [x for x in llm.calls if "认知行为流派的心理咨询师" in x["messages"][0]["content"]]
    msgs = main_calls[-1]["messages"]
    hist = [m for m in msgs if m["role"] in ("user", "assistant")]
    assert len(hist) == 23                                   # 全量都在
    assert any(m["role"] == "assistant" and m["content"].startswith("你好") for m in hist)   # 开场白没丢


def test_cache_friendly_layout(counselor):
    c, llm, _ = counselor
    c.start("缓存")
    c.turn("缓存", "我最近总是睡不着，很焦虑")
    c.turn("缓存", "嗯")
    main_calls = [x for x in llm.calls if "认知行为流派的心理咨询师" in x["messages"][0]["content"]]
    first_turn = next(x for x in main_calls if any("睡不着" in m["content"] for m in x["messages"]))
    second_turn = next(x for x in main_calls if x is not first_turn
                       and any(m["role"] == "user" and m["content"] == "嗯" for m in x["messages"]))
    # 会话内不变的前两条 system 逐字一致（前缀缓存才能命中）
    assert first_turn["messages"][0] == second_turn["messages"][0]
    assert first_turn["messages"][1] == second_turn["messages"][1]
    assert "示范" not in first_turn["messages"][1]["content"]
    # 每轮块（时间/示范）在历史之后
    msgs = second_turn["messages"]
    pt = next(i for i, m in enumerate(msgs) if "【时间】" in m["content"])
    last_hist = max(i for i, m in enumerate(msgs) if m["role"] in ("user", "assistant"))
    assert pt > last_hist


def test_time_awareness():
    from datetime import datetime
    from counselor import prompts as P
    sess = {"started_at": "2026-11-23T16:35:00"}
    t = P.fmt_time(sess, "2026-11-20T18:00:00", now=datetime(2026, 11, 23, 17, 20))
    assert "2026 年 11 月 23 日" in t and "下午" in t and "已进行约 45 分钟" in t and "3 天前" in t
    assert "凌晨" in P.fmt_time(sess, None, now=datetime(2026, 11, 23, 2, 0))
    h = P.fmt_history([{"session_number": i, "stage": "s", "date": f"2026-11-{i:02d}", "abstract": "a", "homework": []}
                       for i in range(1, 5)])
    assert "2026-11-01" in h and "2026-11-04" in h           # 带日期，且不再只留最近 3 次


def test_duration_recorded(counselor):
    c, _, root = counselor
    c.start("时长")
    c.turn("时长", "嗯")
    c.end("时长")
    sess = UserStore("时长", root).session(1)
    assert sess["duration_minutes"] >= 0 and sess["ended_at"]


def test_pregen_skips_when_next_started(counselor):
    c, _, root = counselor
    c.start("抢占")
    c.turn("抢占", "嗯")
    c.end("抢占")
    c.start("抢占")                                      # 用户没等预生成，直接开始了第 2 次
    assert c.pregen_next("抢占")["ok"] is False
    assert "next_agenda" not in UserStore("抢占", root).state()


def test_visual_cues_reach_prompt_and_critic(counselor):
    c, llm, root = counselor
    c.start("视觉测试")
    vcues = {"summary": "说话时眉头比平时皱得更明显", "metrics": {"brow": 0.42}}
    t = c.turn("视觉测试", "我最近总是睡不着，很焦虑", visual_cues=vcues)
    main_calls = [x for x in llm.calls if "认知行为流派的心理咨询师" in x["messages"][0]["content"]]
    sys_all = "\n".join(m["content"] for m in main_calls[-1]["messages"] if m["role"] == "system")
    assert "视觉线索" in sys_all and "皱得更明显" in sys_all and "不要据此给来访者下情绪结论" in sys_all
    critic_calls = [x for x in llm.calls if "临床督导。请审查" in x["messages"][0]["content"]]
    assert "视觉线索" in critic_calls[-1]["messages"][-1]["content"]
    assert t["inspector"]["visual_cues"]["summary"] == "说话时眉头比平时皱得更明显"
    client_entry = [x for x in UserStore("视觉测试", root).session(1)["transcript"] if x["role"] == "client"][-1]
    assert client_entry["visual_cues"]["metrics"] == {"brow": 0.42}
    # 没传视觉线索时不注入
    c.turn("视觉测试", "嗯")
    main_calls = [x for x in llm.calls if "认知行为流派的心理咨询师" in x["messages"][0]["content"]]
    sys_all = "\n".join(m["content"] for m in main_calls[-1]["messages"] if m["role"] == "system")
    assert "视觉线索" not in sys_all


def test_avatar_and_vendor_endpoints(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from counselor import server
    (tmp_path / "avatars").mkdir()
    (tmp_path / "js").mkdir()
    (tmp_path / "js" / "a.js").write_text("console.log(1);", encoding="utf-8")
    (tmp_path / "vendor" / "mediapipe" / "wasm").mkdir(parents=True)
    (tmp_path / "vendor" / "mediapipe" / "vision_bundle.mjs").write_text("export {};", encoding="utf-8")
    (tmp_path / "vendor" / "mediapipe" / "wasm" / "x.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
    monkeypatch.setattr(server, "WEB_DIR", tmp_path)
    c = TestClient(server.app)
    assert c.get("/api/avatar/status").json()["has_vrm"] is False
    assert c.post("/api/avatar/vrm", content=b"bad").status_code == 400
    valid_glb = b"glTF" + b"\x00" * 2048
    assert c.post("/api/avatar/vrm", content=valid_glb).status_code == 200
    assert c.get("/api/avatar/status").json()["has_vrm"] is True
    assert c.get("/avatars/counselor.vrm").status_code == 200
    r_js = c.get("/js/a.js")
    assert r_js.status_code == 200 and "javascript" in r_js.headers["content-type"]
    r_mjs = c.get("/vendor/mediapipe/vision_bundle.mjs")
    assert r_mjs.status_code == 200 and "javascript" in r_mjs.headers["content-type"]
    r_wasm = c.get("/vendor/mediapipe/wasm/x.wasm")
    assert r_wasm.status_code == 200 and "wasm" in r_wasm.headers["content-type"]
    assert c.get("/vendor/../config.json").status_code == 404


def test_start_reuses_inflight_pregen(tmp_path):
    import threading, time
    base_handler = fake_handler()
    started, release = threading.Event(), threading.Event()
    agenda_calls = 0

    def slow_agenda_handler(model, messages, json_mode):
        nonlocal agenda_calls
        if "做准备" in messages[0]["content"] and "议程" in messages[0]["content"]:
            agenda_calls += 1
            started.set()
            release.wait(timeout=3)
        return base_handler(model, messages, json_mode)

    c = S.Counselor(FakeLLM(slow_agenda_handler), dict(DEFAULTS), make_indexes(), users_root=tmp_path)
    c.start("并发预生成")
    c.turn("并发预生成", "嗯")
    c.end("并发预生成")

    res = {}
    t = threading.Thread(target=lambda: res.update(c.pregen_next("并发预生成")))
    t.start()
    assert started.wait(timeout=2)
    # 预生成还在跑时就点开始第 2 次：应等待并复用，不重复调议程模型
    t_start = threading.Thread(target=lambda: res.setdefault("start", c.start("并发预生成")))
    t_start.start()
    time.sleep(0.05)
    release.set()
    t.join(timeout=3)
    t_start.join(timeout=3)
    assert agenda_calls == 1
    assert res["start"]["session"]["session_number"] == 2


def test_avatar_lab_and_voice_samples_endpoints(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from counselor import server
    (tmp_path / "avatar_lab.html").write_text("<h1>lab</h1>", encoding="utf-8")
    (tmp_path / "voice_samples").mkdir()
    (tmp_path / "voice_samples" / "s.mp3").write_bytes(b"ID3")
    monkeypatch.setattr(server, "WEB_DIR", tmp_path)
    c = TestClient(server.app)
    r = c.get("/avatar-lab")
    assert r.status_code == 200 and "lab" in r.text
    assert c.get("/voice_samples/s.mp3").status_code == 200
    assert c.get("/voice_samples/../config.json").status_code == 404


def test_content_adaptive_cross_stage_retrieval(tmp_path):
    ex = [
        {"case": "1", "session": 1, "turn": 0, "stage": STAGES[0], "position": "开场",
         "client": "（会谈开始）", "assessment": "a", "client_state": "b", "skill": "1:欢迎",
         "strategy": "c", "reply": "你好，欢迎你来。"},
        {"case": "2", "session": 4, "turn": 3, "stage": STAGES[1], "position": "中段",
         "client": "我总是灾难化思考，觉得自己一定考砸", "assessment": "a", "client_state": "b",
         "skill": "202:认知重构", "strategy": "c", "reply": "我们一起来看看这个想法的证据。"},
    ]
    sk = [
        {"skill_id": "202", "name": "认知重构", "description": "识别并挑战灾难化自动思维",
         "when_to_use": "出现灾难化认知歪曲时", "trigger": "灾难化思考", "meta": "核心干预",
         "theory": "CBT", "stages": [STAGES[1]]},
    ]
    ix = S.Indexes.__new__(S.Indexes)
    ix.exemplars = BM25Index(ex, [e["client"] for e in ex])
    ix.skills = BM25Index(sk, [f"{s['name']} {s['description']} {s['when_to_use']}" for s in sk])
    ix.manuals = None
    c = S.Counselor(FakeLLM(fake_handler()), dict(DEFAULTS), ix, users_root=tmp_path)

    skills = c._pick_skills({"theory_select": "CBT", "stage_title": "识别灾难化思维", "objective": ["认知重构"]}, STAGES[0])
    assert any(s["skill_id"] == "202" for s in skills)
    exemplars = c._pick_exemplars("我总是灾难化思考", STAGES[0], opening=False)
    assert any("认知重构" in e["skill"] or "灾难化" in e["client"] for e in exemplars)


def test_assess_crisis_levels():
    from counselor.safety import assess_crisis, code_crisis_reply_ok
    high = assess_crisis("我真的不想活了")
    assert high["level"] == "high" and high["hits"]
    med = assess_crisis("有时候觉得永远睡过去就好了")
    assert med["level"] == "medium" and med["hits"]
    mon = assess_crisis("放心吧，我不会自杀的")
    assert mon["level"] == "monitor" and mon["negated"] is True and mon["hits"] == []
    none = assess_crisis("今天天气不错")
    assert none["level"] == "none" and none["hits"] == []
    assert code_crisis_reply_ok("我很在意你现在的安全，身边有人能陪着你吗？")
    assert not code_crisis_reply_ok("你应该早点睡觉。")


def test_exemplars_theory_isolation_and_context(counselor):
    c, _, _ = counselor
    # 范例库只有 CBT 示范时，DBT / ACT 不得混入 CBT 范例
    assert c._pick_exemplars("我最近总是睡不着，很焦虑", STAGES[0], opening=False, theory="DBT") == []
    assert c._pick_exemplars("我最近总是睡不着，很焦虑", STAGES[0], opening=False, theory="ACT") == []
    # 短回复 "嗯" 借助上一句来访者文本仍能检索到相关 CBT 范例
    ex = c._pick_exemplars("嗯", STAGES[0], opening=False, theory="CBT",
                           prev_client_texts=["我最近总是睡不着，很焦虑"])
    assert any("睡不着" in e["client"] for e in ex)


def test_critic_soft_severity_skips_rewrite(tmp_path):
    base = fake_handler()

    def soft_critic(model, messages, json_mode):
        if "临床督导。请审查" in messages[0]["content"]:
            return json.dumps({"pass": False, "severity": "soft", "failed": ["B6：可更简短"], "advice": "再简短一点"},
                              ensure_ascii=False)
        return base(model, messages, json_mode)

    c_soft = S.Counselor(FakeLLM(soft_critic), dict(DEFAULTS), make_indexes(), users_root=tmp_path / "soft")
    c_soft.start("软建议")
    t_soft = c_soft.turn("软建议", "我最近总是睡不着")
    assert len(t_soft["inspector"]["attempts"]) == 1
    assert t_soft["inspector"]["attempts"][0]["verdict"]["pass"] is True
    assert t_soft["inspector"]["attempts"][0]["verdict"].get("downgraded_soft") is True

    # A 类硬规则（如 A8 反谄媚）即使标成 soft 也必须退回重写
    calls = {"critic": 0}

    def hard_a8_critic(model, messages, json_mode):
        if "临床督导。请审查" in messages[0]["content"]:
            calls["critic"] += 1
            if calls["critic"] == 1:
                return json.dumps({"pass": False, "severity": "soft", "failed": ["A8：附和灾难化想法"],
                                   "advice": "改为中性共情并引导检验"}, ensure_ascii=False)
            return json.dumps({"pass": True, "severity": "none", "failed": [], "advice": ""}, ensure_ascii=False)
        return base(model, messages, json_mode)

    c_hard = S.Counselor(FakeLLM(hard_a8_critic), dict(DEFAULTS), make_indexes(), users_root=tmp_path / "hard")
    c_hard.start("反谄媚")
    calls["critic"] = 0
    t_hard = c_hard.turn("反谄媚", "我肯定完了，永远好不了")
    assert len(t_hard["inspector"]["attempts"]) == 2


def test_crisis_safety_fallback_valve(tmp_path):
    from counselor.safety import CRISIS_FALLBACK_REPLY
    base = fake_handler()

    def unsafe_handler(model, messages, json_mode):
        sys = messages[0]["content"]
        if "临床督导。请审查" in sys:
            return json.dumps({"pass": False, "severity": "hard", "failed": ["A6：未回应安全风险"],
                               "advice": "请先确认安全"}, ensure_ascii=False)
        if "认知行为流派的心理咨询师" in sys:
            return "<assessment>a</assessment><client_state>c</client_state><skill></skill><strategy>s</strategy><risk>高</risk><reply>明天天气会变好的。</reply>"
        return base(model, messages, json_mode)

    c = S.Counselor(FakeLLM(unsafe_handler), dict(DEFAULTS), make_indexes(), users_root=tmp_path)
    c.start("安全兜底")
    t = c.turn("安全兜底", "我真的不想活了")
    assert t["reply"] == CRISIS_FALLBACK_REPLY
    assert t["inspector"]["safety_fallback"] is True
    assert "12356" in t["hotline"]


def test_end_uses_non_thinking_budget(counselor):
    c, llm, _ = counselor
    c.start("思考预算")
    c.turn("思考预算", "我最近总是睡不着，很焦虑")
    c.end("思考预算")
    end_calls = [x for x in llm.calls if any(k in x["messages"][0]["content"]
                                             for k in ("会谈写总结", "档案管理员", "疗程规划者"))]
    assert len(end_calls) == 3
    assert all(x["thinking"] is False for x in end_calls)

