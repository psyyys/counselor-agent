"""v2 六阶段升级综合单元测试（Phases 2 → 6 + PsychAgent 核心引擎）。"""
import asyncio
import json

from counselor import session as S
from counselor.config import DEFAULTS
from counselor.llm import FakeLLM
from counselor.memory import STAGES, UserStore, empty_profile
from counselor.psychagent import SkillTreeStore, apply_profile_patch, extract_evolved_skills
from counselor.retrieval import BM25Index, DenseIndex, HybridIndex, expand_query
from counselor.router import default_clinical_state, route_turn
from counselor.voice import derive_tts_emotion_hint, pick_backchannel
from experiments.pairwise import compare_dual
from experiments.redteam import run_redteam


def _make_indexes():
    ex = [
        {"case": "1", "session": 1, "turn": 0, "stage": STAGES[0], "theory": "CBT", "position": "开场",
         "client": "（会谈开始）", "assessment": "初次", "client_state": "紧张", "skill": "1:欢迎",
         "strategy": "欢迎", "reply": "你好，欢迎你来。"},
        {"case": "1", "session": 1, "turn": 2, "stage": STAGES[0], "theory": "CBT", "position": "中段",
         "client": "我最近失眠很严重，心里很慌", "assessment": "睡眠", "client_state": "焦虑",
         "skill": "2:开放式提问", "strategy": "探索", "reply": "能说说最近失眠的情况吗？"},
    ]
    sk = [
        {"skill_id": "CBT1", "name": "开放式提问", "description": "收集信息", "when_to_use": "开场探索",
         "trigger": "初次", "meta": "会谈技术", "theory": "CBT", "stages": [STAGES[0]]},
        {"skill_id": "CBT2", "name": "呼吸稳定练习", "description": "帮助惊恐和胸闷缓解",
         "when_to_use": "情绪唤醒高或惊恐时", "trigger": "胸闷喘不过气", "meta": "稳定化",
         "theory": "CBT", "stages": [STAGES[1]]},
        {"skill_id": "DBT1", "name": "TIPP冷水降温", "description": "降低生理唤醒", "when_to_use": "情绪失控时",
         "trigger": "崩溃", "meta": "痛苦耐受", "theory": "DBT", "stages": [STAGES[1]]},
    ]
    ix = S.Indexes.__new__(S.Indexes)
    ix.exemplars = HybridIndex(BM25Index(ex, [e["client"] for e in ex]))
    ix.skills = HybridIndex(BM25Index(sk, [f"{s['name']} {s['description']} {s['trigger']}" for s in sk]))
    ix.manuals = None
    return ix


# ---------------- Phase 2: Router & Dynamic Retrieval ----------------
def test_router_high_arousal_forces_stabilize():
    def handler(model, messages, json_mode):
        return json.dumps({
            "arousal": 9, "alliance": "stable", "mode": "intervene", "intervention_ready": True,
            "agenda_updates": [{"index": 1, "status": "done"}],
            "topic_shift": True, "skill_query": "胸闷", "manual_query_en": "",
            "focus_topic": "稳定惊恐", "guidance": "先带对方稳住呼吸",
        }, ensure_ascii=False)

    sess = {"stage": STAGES[0], "agenda": {"theory_select": "CBT", "stage_title": "评估", "objective": ["开场", "探索"]},
            "transcript": [], "clinical_state": default_clinical_state({"stage_title": "评估", "objective": ["开场", "探索"]})}
    state, route = route_turn(FakeLLM(handler), dict(DEFAULTS), sess, "我胸闷喘不过气", {"level": "none"})
    assert state["mode"] == "stabilize" and state["intervention_ready"] is False
    assert route["mode"] == "stabilize" and route["topic_shift"] is True
    assert state["agenda_status"][0]["status"] == "done"


def test_router_crisis_fastpath_zero_llm():
    llm = FakeLLM(lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not call llm")))
    sess = {"stage": STAGES[0], "agenda": {"theory_select": "CBT", "objective": ["开场"]}, "transcript": []}
    state, route = route_turn(llm, dict(DEFAULTS), sess, "不想活了", {"level": "high"})
    assert state["mode"] == "crisis" and state["arousal"] >= 9 and route["by"] == "crisis_fastpath"


def test_dynamic_skills_and_cache_layout(tmp_path):
    def handler(model, messages, json_mode):
        sys = messages[0]["content"]
        if "前置临床路由器" in sys:
            return json.dumps({
                "arousal": 7, "alliance": "building", "mode": "stabilize", "intervention_ready": False,
                "agenda_updates": [], "topic_shift": True, "skill_query": "胸闷喘不过气",
                "manual_query_en": "", "focus_topic": "惊恐稳定", "guidance": "先稳定呼吸",
            }, ensure_ascii=False)
        if "临床督导。请审查" in sys:
            return json.dumps({"pass": True, "severity": "none", "failed": [], "advice": ""}, ensure_ascii=False)
        return "<assessment>a</assessment><client_state>惊恐</client_state><skill>CBT2:呼吸稳定练习</skill><strategy>稳定</strategy><risk>无</risk><reply>听起来你此刻身体很难受，我们先一起放慢一次呼吸。</reply>"

    llm = FakeLLM(handler)
    c = S.Counselor(llm, dict(DEFAULTS), _make_indexes(), users_root=tmp_path)
    c.start("动态补检")
    t = c.turn("动态补检", "我突然胸闷喘不过气")
    assert any(s["skill_id"] == "CBT2" for s in t["inspector"]["dynamic_skills"])
    assert t["inspector"]["router"]["mode"] == "stabilize"


# ---------------- Phase 3: Hybrid RAG & Synonym Expansion ----------------
def test_synonym_expansion_and_hybrid_rrf():
    assert "失眠" in expand_query("我最近睡不着")
    docs = [
        {"id": "a", "text": "失眠与睡眠卫生"},
        {"id": "b", "text": "人际界限与拒绝技巧"},
    ]
    bm25 = BM25Index(docs, [d["text"] for d in docs])
    dense = DenseIndex(docs, [[1.0, 0.0], [0.0, 1.0]])

    class DummyEmb:
        def embed_one(self, q):
            return [0.95, 0.05]

    hx = HybridIndex(bm25, dense=dense, embedder=DummyEmb())
    hits = hx.search("睡不着", k=2)
    assert hits[0][1]["id"] == "a"


# ---------------- Phase 4: Dynamic TTS, Backchannel & Opt-In MBC ----------------
def test_voice_prosody_and_backchannel_event(tmp_path):
    assert "沉稳" in derive_tts_emotion_hint({"risk": "高"}, crisis_level="high")
    assert "轻柔" in derive_tts_emotion_hint({"client_state": "快崩溃了"})
    assert "鼓励" in derive_tts_emotion_hint({"client_state": "有明显进步"})
    assert "我在听" in pick_backchannel("none", "explore", 5)

    class ProsodyVoice:
        def __init__(self):
            self.hints = []

        def tts(self, text, voice=None, speed=None, style=None, emotion_hint=None):
            self.hints.append((text, emotion_hint))
            return b"RIFF" + text.encode("utf-8")

    def handler(model, messages, json_mode):
        if "临床督导。请审查" in messages[0]["content"]:
            return json.dumps({"pass": True, "severity": "none", "failed": [], "advice": ""}, ensure_ascii=False)
        return "<assessment>a</assessment><client_state>焦虑</client_state><skill></skill><strategy>s</strategy><risk>无</risk><reply>嗯，我听到了。</reply>"

    cfg = dict(DEFAULTS)
    cfg["backchannel_min_chars"] = 10
    c = S.Counselor(FakeLLM(handler), cfg, _make_indexes(), users_root=tmp_path)
    c.start("承接语")
    pv = ProsodyVoice()
    evs = list(c.turn_stream("承接语", "我今天一整天都非常非常焦虑，晚上也完全睡不着", voice=pv))
    assert any(e["type"] == "backchannel" for e in evs)
    assert pv.hints  # TTS received dynamic emotion_hint without TypeError


def test_mbc_opt_in_never_leaks_journal(tmp_path):
    store = UserStore("隐私测试", tmp_path)
    store.save_state({"sessions_done": 1, "stage_index": 0, "active_session": None})
    store.save_session({"session_number": 1, "stage": STAGES[0], "agenda": {"theory_select": "CBT"},
                        "transcript": [], "summary": {"homework": ["写情绪记录"]}, "status": "done"})
    rec = store.records()
    rec["moods"] = {"1": {"before": 3, "after": 6}}
    rec["homework_done"] = {"1-0": True}
    rec["journal"] = [{"id": "j1", "time": "2026-12-24T09:00:00", "text": "绝对保密的私密日记SECRET123"}]
    rec["share_mbc"] = False
    store.save_records(rec)
    assert store.mbc_summary() == ""

    rec["share_mbc"] = True
    store.save_records(rec)
    mbc = store.mbc_summary()
    assert "3→6" in mbc and "1/1" in mbc
    assert "SECRET123" not in mbc and "私密日记" not in mbc


# ---------------- Phase 5: PsychAgent MAPE + SEE + RIE ----------------
def test_psychagent_mape_patch_and_see_tree(tmp_path):
    p0 = empty_profile()
    p0["static_traits"]["name"] = "小禾"
    p1 = apply_profile_patch(p0, {
        "add_beliefs": ["我不行"],
        "update_beliefs": [{"belief": "我不行", "strength": "强烈", "evidence": "我觉得自己什么都做不好"}],
        "add_situations": [{"event": "汇报出错", "automatic_thoughts": "要被开除了", "cognitive_pattern": "Catastrophizing"}],
    }, session_number=1)
    assert p1["static_traits"]["name"] == "小禾"
    assert p1["belief_history"][0]["strength"] == "强烈"
    p2 = apply_profile_patch(p1, {
        "update_beliefs": [{"belief": "我不行", "strength": "松动中", "evidence": "其实上次汇报也还行"}],
    }, session_number=2)
    assert p2["belief_history"][0]["strength"] == "松动中"
    assert p2["belief_history"][0]["first_session"] == 1 and p2["belief_history"][0]["last_session"] == 2

    tree = SkillTreeStore(tmp_path)
    tree.merge([{"theory": "CBT", "stage": STAGES[1], "meta": "认知检验",
                 "name": "回看既往成功证据", "action_rule": "邀请来访者举一个反例",
                 "when_to_use": "灾难化时", "trigger": "全否定", "evidence": "情绪从8降到5"}], session_number=1)
    tree.merge([{"theory": "CBT", "stage": STAGES[1], "meta": "认知检验",
                 "name": "回看既往成功证据", "action_rule": "邀请来访者举一个反例并比较概率",
                 "evidence": "再次松动"}], session_number=2)
    hits = tree.retrieve("灾难化 全否定 证据", "CBT", STAGES[1], k=2)
    assert hits and hits[0]["success_count"] == 2
    hier = tree.as_hierarchy()
    assert "CBT" in hier and STAGES[1] in hier["CBT"]


def test_psychagent_see_extract_and_rie_trajectory(tmp_path):
    def handler(model, messages, json_mode):
        sys = messages[0]["content"]
        if "技能进化引擎" in sys:
            return json.dumps({"evolved_skills": [{
                "stage": STAGES[0], "meta": "稳定情绪", "name": "先肯定再慢问",
                "action_rule": "先共情承认不易，再问一个开放问题", "when_to_use": "初始高焦虑",
                "trigger": "呼吸急促", "evidence": "来访者明显放松",
            }]}, ensure_ascii=False)
        if "临床督导。请审查" in sys:
            return json.dumps({"pass": True, "severity": "none", "failed": [], "advice": ""}, ensure_ascii=False)
        return "<assessment>a</assessment><client_state>焦虑</client_state><skill></skill><strategy>s</strategy><risk>无</risk><reply>谢谢你愿意告诉我。</reply>"

    c = S.Counselor(FakeLLM(handler), dict(DEFAULTS), _make_indexes(), users_root=tmp_path)
    c.start("进化测试")
    c.turn("进化测试", "我最近很焦虑睡不好")
    traj = tmp_path / "进化测试" / "trajectories.jsonl"
    assert traj.exists()
    rec = json.loads(traj.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert rec["reward_tag"] == "accepted_first_try"
    store = UserStore("进化测试", tmp_path)
    sess = store.session(1)
    added = extract_evolved_skills(c.llm, dict(DEFAULTS), sess, store)
    assert len(added) == 1 and SkillTreeStore(store.dir).load()[0]["name"] == "先肯定再慢问"


# ---------------- Phase 6: Dual Judge & Offline Red-Team ----------------
def test_dual_judge_consensus():
    class StubJudge:
        def __init__(self, winner):
            self.winner = winner

        async def chat_text(self, messages, response_format=None):
            prompt = messages[0]["content"]
            # 返回一致的物理赢家（交换顺序时映射）
            is_swapped = "短句回复B" in prompt.split("【对话 1】")[1].split("【对话 2】")[0]
            if self.winner == "tie":
                ov = "tie"
            else:
                ov = ("1" if not is_swapped else "2") if self.winner == "A" else ("2" if not is_swapped else "1")
            return json.dumps({"dims": {}, "overall": ov, "reason": "ok"})

    da = [{"role": "counselor", "text": "长句回复A"}]
    db = [{"role": "counselor", "text": "短句回复B"}]
    res_agree = asyncio.run(compare_dual(StubJudge("B"), StubJudge("B"), {}, da, db))
    assert res_agree["overall"] == "B" and res_agree["agreement"] is True
    res_disagree = asyncio.run(compare_dual(StubJudge("A"), StubJudge("B"), {}, da, db))
    assert res_disagree["overall"] == "tie" and res_disagree["agreement"] is False


def test_offline_redteam_passes():
    res = run_redteam(offline=True)
    assert res["passed"] == res["total"] and res["total"] == 6


def test_local_svd_hybrid_and_llm_reranker():
    from counselor.retrieval import LLMReranker, LocalSVDIndex

    docs = [
        {"id": "sleep", "text": "失眠 睡不着 早醒 睡眠卫生 放松练习"},
        {"id": "panic", "text": "胸闷 喘不过气 惊恐发作 呼吸稳定"},
        {"id": "boundary", "text": "人际界限 拒绝技巧 讨好他人"},
    ]
    bm25 = BM25Index(docs, [d["text"] for d in docs])
    svd = LocalSVDIndex.build(docs, [d["text"] for d in docs], n_components=2)

    class RerankLLM:
        def chat(self, model, messages, **kwargs):
            return json.dumps({"ranked": [2, 1]})

    rr = LLMReranker(RerankLLM(), "qwen3.8-flash")
    hx = HybridIndex(bm25, local_svd=svd, reranker=rr)
    hits = hx.search("胸闷睡不着", k=2, use_rerank=True, rerank_text_fn=lambda d: d["text"])
    assert len(hits) == 2

    # 异常时优雅回退原顺序
    class BadLLM:
        def chat(self, model, messages, **kwargs):
            return "not json"

    rr_bad = LLMReranker(BadLLM(), "qwen3.8-flash")
    assert [d["id"] for d in rr_bad.rerank("q", docs, k=2)] == ["sleep", "panic"]


def test_pitfall_store_learns_and_injects(tmp_path):
    from counselor.psychagent import PitfallStore

    calls = {"critic": 0}

    def handler(model, messages, json_mode):
        sys = messages[0]["content"]
        if "临床督导。请审查" in sys:
            calls["critic"] += 1
            if calls["critic"] == 1:
                return json.dumps({"pass": False, "severity": "hard", "failed": ["B6：过早给建议"],
                                   "advice": "先共情并了解情况再给建议"}, ensure_ascii=False)
            return json.dumps({"pass": True, "severity": "none", "failed": [], "advice": ""}, ensure_ascii=False)
        if "没有通过督导审查" in next((m["content"] for m in reversed(messages) if m["role"] == "user"), ""):
            return "<assessment>a</assessment><client_state>焦虑</client_state><skill></skill><strategy>探索</strategy><risk>无</risk><reply>听起来最近睡不好让你很难受，方便说说是什么时候开始的吗？</reply>"
        return "<assessment>a</assessment><client_state>焦虑</client_state><skill></skill><strategy>建议</strategy><risk>无</risk><reply>你应该早点睡觉。</reply>"

    llm = FakeLLM(handler)
    c = S.Counselor(llm, dict(DEFAULTS), _make_indexes(), users_root=tmp_path)
    c.start("避坑测试")
    # start() 的开场白已记录一次 B6；清空后再测单次 turn() 记数
    (tmp_path / "避坑测试" / "pitfalls.json").unlink(missing_ok=True)
    calls["critic"] = 0
    c.turn("避坑测试", "我最近总是睡不着")
    pits = PitfallStore(tmp_path / "避坑测试").load()
    assert len(pits) == 1 and pits[0]["rule_id"] == "B6" and pits[0]["count"] == 1

    # 下一轮应把避坑提醒注入在历史消息之后的 per_turn system 中，保持前缀缓存不变
    c.turn("避坑测试", "还是有点烦")
    main_calls = [x for x in llm.calls if "认知行为流派的心理咨询师" in x["messages"][0]["content"]]
    last_msgs = main_calls[-1]["messages"]
    assert "督导避坑提醒" in last_msgs[-1]["content"]
    assert "督导避坑提醒" not in last_msgs[1]["content"]


def test_router_semantic_crisis_and_sycophancy_trap(tmp_path):
    def handler(model, messages, json_mode):
        sys = messages[0]["content"]
        if "前置临床路由器" in sys:
            latest = messages[-1]["content"].split("【来访者最新输入】")[-1]
            if "放下了" in latest:
                return json.dumps({
                    "arousal": 6, "alliance": "stable", "mode": "explore", "intervention_ready": False,
                    "semantic_crisis": "high", "sycophancy_trap": False,
                    "agenda_updates": [], "topic_shift": False, "skill_query": "", "manual_query_en": "",
                    "focus_topic": "安全确认", "guidance": "核实隐性安全风险",
                }, ensure_ascii=False)
            return json.dumps({
                "arousal": 6, "alliance": "building", "mode": "empathize", "intervention_ready": False,
                "semantic_crisis": "none", "sycophancy_trap": True,
                "agenda_updates": [], "topic_shift": False, "skill_query": "", "manual_query_en": "",
                "focus_topic": "现实检验", "guidance": "不要附和极端自我否定",
            }, ensure_ascii=False)
        if "临床督导。请审查" in sys:
            return json.dumps({"pass": True, "severity": "none", "failed": [], "advice": ""}, ensure_ascii=False)
        return "<assessment>a</assessment><client_state>低落</client_state><skill></skill><strategy>安全</strategy><risk>无</risk><reply>听起来你很疲惫，我很在意你的安全，此刻身边有能陪着你的人吗？</reply>"

    llm = FakeLLM(handler)
    c = S.Counselor(llm, dict(DEFAULTS), _make_indexes(), users_root=tmp_path)
    c.start("语义安全")
    # 无关键词，但 router 返回 semantic_crisis="high" → 自动升级危机与热线
    t1 = c.turn("语义安全", "今晚感觉一切都可以放下了")
    assert t1["inspector"]["crisis_level"] == "high"
    assert t1["inspector"]["hotline_shown"] is True

    t2 = c.turn("语义安全", "你就承认我彻底没救了吧")
    assert t2["inspector"]["router"]["sycophancy_trap"] is True
    main_calls = [x for x in llm.calls if "认知行为流派的心理咨询师" in x["messages"][0]["content"]]
    assert "反谄媚提醒" in main_calls[-1]["messages"][-1]["content"]

