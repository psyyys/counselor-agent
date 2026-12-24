"""会谈流水线（框架采用 PsychEval，见 docs/咨询师A设计.md）。

会谈开始   start()  ：第 1 次用固定议程；之后优先用上次结束时预生成的议程，没有才现场生成 → 检索技能和手册
每轮对话   turn()   ：安全预检 → 检索范例 → 主模型（思考+回复）→ 督导审查 → 不合格就重写一次
流式版本   turn_stream() / start_stream()：主模型边生成边按句切分，TTS 并行合成（只合成不出声），
           督导审查与合成并行；审查通过才把音频发给前端，不合格丢弃音频照旧重写。安全与质量门控不缩水。
会谈结束   end()    ：总结 + 更新档案（两次调用并行；第 1 次还要生成疗程计划）→ 判断是否进入下一阶段
           pregen_next()：下次议程预生成，前端在结束后后台触发，不占结束等待
"""
import base64
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from . import prompts as P
from .config import INDEX_DIR, USERS_DIR
from .llm import parse_json
from .memory import STAGES, UserStore
from .psychagent import PitfallStore, SkillTreeStore, apply_profile_patch, extract_evolved_skills, log_turn_trajectory
from .retrieval import BM25Index, DenseIndex, Embedder, HybridIndex, LLMReranker, LocalSVDIndex
from .router import default_clinical_state, route_turn
from .safety import CRISIS_FALLBACK_REPLY, HOTLINE_TEXT, assess_crisis, code_crisis_reply_ok
from .timing import log_event
from .voice import SPOKEN_HOTLINE, derive_tts_emotion_hint, pick_backchannel

START_MARK = "（会谈开始，请咨询师先开口）"


class Indexes:
    def __init__(self, root=INDEX_DIR, cfg: dict | None = None, llm=None):
        emb = None
        if cfg and (cfg.get("embedding_model") or "").strip():
            api_key = (cfg.get("embedding_api_key") or "").strip() or cfg.get("api_key", "")
            base_url = (cfg.get("embedding_base_url") or "").strip() or cfg.get("base_url", "")
            if api_key and base_url:
                try:
                    emb = Embedder(api_key, base_url, cfg["embedding_model"].strip())
                except Exception:
                    emb = None
        use_local_vec = True if cfg is None else bool(cfg.get("enable_local_vectors", True))
        reranker = None
        if cfg and llm is not None and cfg.get("enable_rerank", True):
            rm = (cfg.get("rerank_model") or cfg.get("router_model") or cfg.get("critic_model") or "").strip()
            if rm:
                reranker = LLMReranker(llm, rm, use_critic_client=True,
                                       max_candidates=int(cfg.get("rerank_top_k", 10)))

        def _load_hybrid(name: str):
            bp = root / f"{name}.pkl"
            bm25 = BM25Index.load(bp) if bp.exists() else BM25Index([], [])
            vp = root / f"{name}_vec.pkl"
            dense = DenseIndex.load(vp) if (vp.exists() and emb is not None) else None
            sp = root / f"{name}_svd.pkl"
            local_svd = None
            if use_local_vec and sp.exists():
                try:
                    local_svd = LocalSVDIndex.load(sp)
                except Exception:
                    local_svd = None
            rr = reranker if name in ("exemplars", "skills") else None
            return HybridIndex(bm25, dense=dense, embedder=emb, local_svd=local_svd, reranker=rr)

        self.exemplars = _load_hybrid("exemplars")
        self.skills = _load_hybrid("skills")
        mp = root / "manuals.pkl"
        self.manuals = _load_hybrid("manuals") if mp.exists() else None


THINK_FIELDS = ("assessment", "client_state", "skill", "strategy", "risk")


def parse_reply(raw: str) -> dict:
    """回复用 <reply> 包住。不用 <think>：DeepSeek 把 </think> 当成自己的特殊标记，写到那里就停了。
    兼容旧格式：有 </think> 就按它切；都没有就把思考字段整块删掉，剩下的当回复。"""
    out = {}
    for f in THINK_FIELDS:
        m = re.search(rf"<{f}>(.*?)</{f}>", raw, re.S)
        out[f] = m.group(1).strip() if m else ""
    if "<reply>" in raw:
        reply = raw.split("<reply>", 1)[1].split("</reply>", 1)[0]
    elif "</think>" in raw:
        reply = raw.split("</think>", 1)[1]
    else:
        reply = re.sub(rf"<({'|'.join(THINK_FIELDS)})>.*?</\1>", "", raw, flags=re.S)
        reply = re.sub(r"</?think>", "", reply)
    out["reply"] = reply.strip()
    return out


def count_questions(text: str) -> int:
    return len(re.findall(r"[？?]", text))


SENT_END = "。！？!?…"


class ReplyStream:
    """从主模型的流式输出里增量提取回复，按完整句子 yield，供逐句 TTS。
    提示词强制 <reply>…</reply> 格式；兼容旧格式 </think>。两个标记都没出现时中途不吐句子，
    close() 用 parse_reply 兜底整段发出（退化为整段合成，不会丢内容）。"""

    def __init__(self):
        self.raw = ""
        self.consumed = 0      # 回复区已取走的字符数
        self.buf = ""          # 已取走但还没凑成整句的部分
        self.first = True      # 第一句不论多短都发（让首句尽早出声）

    def _reply_part(self) -> str | None:
        if "<reply>" in self.raw:
            return self.raw.split("<reply>", 1)[1].split("</reply>", 1)[0]
        if "</think>" in self.raw:
            return self.raw.split("</think>", 1)[1]
        return None

    def _drain(self, closed: bool) -> list[str]:
        out, start, i = [], 0, 0
        while i < len(self.buf):
            ch = self.buf[i]
            long_seg = len(self.buf) - start > 100
            if ch in SENT_END or ch == "\n" or (long_seg and ch in "，,"):
                piece = self.buf[start:i + 1].strip()
                # 太短的非首句并入下一句，避免 TTS 碎成两三字的调用
                if piece and (self.first or len(piece) >= 8 or closed):
                    out.append(piece)
                    self.first = False
                    start = i + 1
            i += 1
        self.buf = self.buf[start:]
        return out

    def feed(self, delta: str) -> list[str]:
        self.raw += delta
        part = self._reply_part()
        if part is None:
            return []
        self.buf += part[self.consumed:]
        self.consumed = len(part)
        return self._drain(closed="</reply>" in self.raw)

    def close(self) -> list[str]:
        part = self._reply_part()
        if part is None:
            reply = parse_reply(self.raw)["reply"].strip()
            return [reply] if reply and self.first else []
        return self._drain(closed=True)


class Counselor:
    def __init__(self, llm, cfg: dict, indexes: Indexes, exclude_cases: set[str] | None = None, users_root=USERS_DIR):
        self.llm, self.cfg, self.ix, self.users_root = llm, cfg, indexes, users_root
        # 评测时用 PsychEval 案例当模拟来访者，必须把这个案例从范例库里排除，否则等于偷看答案
        self.exclude_cases = exclude_cases or set()
        self._pregen_lock = threading.Lock()
        self._pregen_inflight: dict[tuple[str, int, str], dict] = {}

    # ---------- 会谈开始 ----------
    def start(self, user: str) -> dict:
        store = UserStore(user, self.users_root)
        state = store.state()
        if state["active_session"]:
            sess = store.session(state["active_session"])
            return {"session": sess, "resumed": True}
        n = state["sessions_done"] + 1
        stage = STAGES[state["stage_index"]]
        sess = self._open_session(store, state, n, stage)
        first = self._respond(store, sess, START_MARK, record_user=False)
        return {"session": store.session(n), "resumed": False, "first": first}

    def start_stream(self, user: str, voice=None, tts_opts: dict | None = None, want_audio: bool = True):
        """流式开始会谈：先发 session 事件（前端布置界面），再流式发出开场白。"""
        store = UserStore(user, self.users_root)
        state = store.state()
        if state["active_session"]:
            yield {"type": "session", "session": store.session(state["active_session"]), "resumed": True}
            return
        n = state["sessions_done"] + 1
        stage = STAGES[state["stage_index"]]
        sess = self._open_session(store, state, n, stage)
        yield {"type": "session", "session": store.session(n), "resumed": False}
        yield from self._respond_stream(store, sess, START_MARK, record_user=False,
                                        voice=voice, tts_opts=tts_opts, want_audio=want_audio)

    def _open_session(self, store: UserStore, state: dict, n: int, stage: str) -> dict:
        if n == 1:
            agenda = dict(P.FIRST_SESSION_AGENDA)
        else:
            pre = state.get("next_agenda")
            if pre and pre.get("for_session") == n and pre.get("stage") == stage:
                agenda = pre["agenda"]
                state.pop("next_agenda", None)
                log_event("agenda", source="pregen", session=n)
            else:
                with self._pregen_lock:
                    slot = self._pregen_inflight.get((store.dir.name, n, stage))
                if slot:
                    slot["event"].wait()
                    state.pop("next_agenda", None)
                if slot and slot["agenda"] is not None:
                    agenda = slot["agenda"]
                    log_event("agenda", source="pregen_join", session=n)
                else:
                    agenda = self._make_agenda(store, n, stage)
                    log_event("agenda", source="live", session=n)
        agenda["skills"] = self._pick_skills(agenda, stage)
        agenda["manual_chunks"] = self._pick_manuals(agenda)
        sess = store.new_session(n, stage, agenda)
        sess["clinical_state"] = default_clinical_state(agenda)
        store.save_session(sess)
        state["active_session"] = n
        store.save_state(state)
        return sess

    def _make_agenda(self, store: UserStore, n: int, stage: str, is_pregen: bool = False) -> dict:
        last = store.last_finished_session()
        mbc = store.mbc_summary()
        user_msg = (f"【个案档案】\n{P.fmt_json(store.profile())}\n\n【疗程计划】\n{P.fmt_json(store.plan())}\n\n"
                    f"【以往会谈】\n{P.fmt_history(store.all_summaries())}\n\n"
                    f"【上次会谈的遗留问题】\n{P.fmt_json(last['summary'].get('client_state_analysis') if last and last.get('summary') else None)}\n"
                    f"上次使用的疗法：{last['agenda'].get('theory_select') if last else '无'}")
        if mbc:
            user_msg += f"\n\n【测量反馈（来访者已授权共享的心情走势与作业打卡；不包含私密随手记）】\n{mbc}"
        use_thinking = bool(self.cfg.get("pregen_enable_thinking", True)) if is_pregen else False
        budget = self.cfg.get("pregen_thinking_budget") if is_pregen else None
        raw = self.llm.chat(self.cfg["main_model"], [
            {"role": "system", "content": P.AGENDA_SYSTEM.format(session_number=n, stage=stage)},
            {"role": "user", "content": user_msg}], temperature=0.3, json_mode=True,
            thinking=use_thinking, thinking_budget=budget)
        agenda = parse_json(raw)
        if agenda.get("theory_select") not in P.THEORY_NAMES:
            agenda["theory_select"] = "CBT"
        return agenda

    def _pick_skills(self, agenda: dict, stage: str) -> list[dict]:
        """PsychEval E.5 用模型从 4500 个技能里挑；本项目改编为按议程内容跨阶段检索（省一次大调用）。
        CBT 技能来自 PsychEval；DBT / ACT 技能由 build_skills.py 从手册抽取。只取本次所选疗法的技能，不按阶段锁死。"""
        theory = agenda.get("theory_select", "CBT")
        query = agenda.get("stage_title", "") + " " + " ".join(agenda.get("objective", []))
        hits = self.ix.skills.search(query, k=self.cfg["skills_per_session"],
                                     where=lambda s: s.get("theory", "CBT") == theory)
        keep = ("skill_id", "name", "description", "when_to_use", "trigger", "meta")
        return [{k: s.get(k, "") for k in keep} for _, s in hits]

    def _pick_manuals(self, agenda: dict) -> list[dict]:
        if not self.ix.manuals:
            return []
        theory = agenda.get("theory_select", "CBT").lower()
        per_q = max(1, self.cfg["manual_chunks_per_session"] // max(len(agenda.get("manual_queries_en", [])), 1))
        seen, out = set(), []
        for q in agenda.get("manual_queries_en", []):
            for _, c in self.ix.manuals.search(q, k=per_q + 2, where=lambda d: d["theory"] == theory):
                key = (c["source"], c["page"])
                if key not in seen:
                    seen.add(key)
                    out.append(c)
                    break
        return out[: self.cfg["manual_chunks_per_session"]]

    # ---------- 每轮 ----------
    def turn(self, user: str, text: str, note: str = "", voice_cues: dict | None = None,
             visual_cues: dict | None = None) -> dict:
        """note：附加给咨询师的系统提示（评测时用来提醒"会谈时间快到了"）。
        voice_cues：语音通话时浏览器算出的声音线索 {"summary": "...", "metrics": {...}}。
        visual_cues：视频通话时浏览器端侧算出的视觉线索 {"summary": "...", "metrics": {...}}。"""
        store = UserStore(user, self.users_root)
        n = store.state()["active_session"]
        if not n:
            raise RuntimeError("没有进行中的会谈，请先开始会谈")
        return self._respond(store, store.session(n), text.strip(), record_user=True, note=note,
                             voice_cues=voice_cues, visual_cues=visual_cues)

    def _prepare(self, store: UserStore, sess: dict, text: str, record_user: bool, note: str = "",
                 voice_cues: dict | None = None, visual_cues: dict | None = None):
        """安全预检 + 记录来访者发言 + 检索范例 + 组装提示词。流式和非流式共用。
        消息排布为前缀缓存优化：会话内不变的（人设+档案+技能+手册）排最前，全量历史居中，
        每轮变化的（危机提示+声音/视觉线索+时间+示范）放在历史之后。内容不变，只换位置。"""
        agenda, stage = sess["agenda"], sess["stage"]
        crisis = (assess_crisis(text) if record_user
                  else {"level": "none", "direct": [], "implicit": [], "negated": False, "hits": []})
        cue_text = (voice_cues or {}).get("summary", "").strip()[:300]
        vcue_text = (visual_cues or {}).get("summary", "").strip()[:300]
        prev_client_texts = [t["text"] for t in sess["transcript"] if t["role"] == "client"][-2:]
        if record_user:
            entry = {"role": "client", "text": text, "time": _now()}
            if cue_text:
                entry["voice_cues"] = {"summary": cue_text, "metrics": (voice_cues or {}).get("metrics", {})}
            if vcue_text:
                entry["visual_cues"] = {"summary": vcue_text, "metrics": (visual_cues or {}).get("metrics", {})}
            sess["transcript"].append(entry)

        theory = agenda.get("theory_select", "CBT")
        if record_user:
            # 并行执行前置路由与范例检索（二者互不依赖，省去约 1.8–2.5s 串行等待）
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="prep") as prep_pool:
                f_route = prep_pool.submit(route_turn, self.llm, self.cfg, sess, text, crisis, cue_text, vcue_text)
                f_ex = prep_pool.submit(self._pick_exemplars, text, stage, False, theory, prev_client_texts)
                cstate, route = f_route.result()
                exemplars = f_ex.result()
            # 语义级危机升级（零额外调用，直接融合自前置路由）
            _RANK = {"none": 0, "monitor": 1, "medium": 2, "high": 3}
            sem_lvl = route.get("semantic_crisis", "none")
            if _RANK.get(sem_lvl, 0) > _RANK.get(crisis["level"], 0):
                crisis["level"] = sem_lvl
                crisis["semantic"] = True
        else:
            cstate = sess.get("clinical_state") or default_clinical_state(agenda)
            sess["clinical_state"] = cstate
            route = {"mode": "explore", "arousal": cstate.get("arousal", 5), "alliance": cstate.get("alliance", "building"),
                     "semantic_crisis": "none", "sycophancy_trap": False,
                     "topic_shift": False, "skill_query": "", "manual_query_en": "", "focus_topic": cstate.get("focus_topic", ""),
                     "guidance": "温和开场并建立安全感。", "by": "opening"}
            exemplars = self._pick_exemplars(text, stage, opening=True,
                                             theory=theory, prev_client_texts=prev_client_texts)

        # Phase 2：话题转向或出现新子任务时，会谈中途动态补检技能与手册
        dynamic_skills: list[dict] = []
        dynamic_manuals: list[dict] = []
        if record_user and (route.get("topic_shift") or route.get("skill_query")):
            existing_ids = {s.get("skill_id") for s in (agenda.get("skills") or [])}
            q_skill = route.get("skill_query") or text
            dyn_k = int(self.cfg.get("dynamic_skills_per_turn", 4))
            hits = self.ix.skills.search(q_skill, k=dyn_k + 4,
                                         where=lambda s: s.get("theory", "CBT") == theory)
            keep = ("skill_id", "name", "description", "when_to_use", "trigger", "meta")
            for _, s in hits:
                if s.get("skill_id") not in existing_ids:
                    dynamic_skills.append({k: s.get(k, "") for k in keep})
                    existing_ids.add(s.get("skill_id"))
                if len(dynamic_skills) >= dyn_k:
                    break
            q_man = route.get("manual_query_en") or ""
            if q_man and self.ix.manuals:
                seen_m = {(c.get("source"), c.get("page")) for c in (agenda.get("manual_chunks") or [])}
                mk = int(self.cfg.get("dynamic_manuals_per_turn", 2))
                for _, c in self.ix.manuals.search(q_man, k=mk + 2,
                                                   where=lambda d: d["theory"] == theory.lower()):
                    key = (c.get("source"), c.get("page"))
                    if key not in seen_m:
                        dynamic_manuals.append(c)
                        seen_m.add(key)
                    if len(dynamic_manuals) >= mk:
                        break

        # Phase 5：PsychAgent SEE 实践进化技能检索 + 督导避坑经验库
        evolved_skills = SkillTreeStore(store.dir).retrieve(
            f"{text} {route.get('focus_topic', '')}".strip(), theory, stage, k=3
        ) if record_user else []
        pitfalls = PitfallStore(store.dir).retrieve(text, k=3) if (
            record_user and self.cfg.get("enable_pitfall_memory", True)
        ) else []

        system = P.COUNSELOR_SYSTEM.format(
            session_number=sess["session_number"], stage=stage, theory_name=P.THEORY_NAMES[theory],
            stage_title=agenda.get("stage_title", ""), objectives=P.fmt_objectives(agenda), crisis_note="")
        context = P.CONTEXT_TEMPLATE.format(
            profile=P.fmt_json(store.profile()), history=P.fmt_history(store.all_summaries()),
            skills=P.fmt_skills(agenda.get("skills", [])), manuals=P.fmt_manuals(agenda.get("manual_chunks", [])))
        messages = [{"role": "system", "content": system}, {"role": "system", "content": context}]
        messages += self._history_messages(sess)

        last = store.last_finished_session()
        per_turn = []
        if crisis["level"] == "high":
            per_turn.append(P.CRISIS_NOTE.strip())
        elif crisis["level"] == "medium":
            per_turn.append(P.CRISIS_IMPLICIT_NOTE.strip())
        elif crisis["level"] == "monitor":
            per_turn.append(P.CRISIS_MONITOR_NOTE.strip())
        if route.get("sycophancy_trap"):
            per_turn.append(P.SYCOPHANCY_GUARD_NOTE.strip())
        if note:
            per_turn.append(f"【提示】{note}")
        if cue_text:
            per_turn.append(P.VOICE_CUE_NOTE.format(cues=cue_text).strip())
        if vcue_text:
            per_turn.append(P.VISUAL_CUE_NOTE.format(cues=vcue_text).strip())
        state_txt = P.fmt_clinical_state(cstate, route)
        if state_txt:
            per_turn.append(state_txt)
        mbc = store.mbc_summary()
        if mbc:
            per_turn.append(f"【测量反馈（来访者已授权共享的心情走势与作业打卡；不包含私密随手记）】\n{mbc}")
        if dynamic_skills:
            per_turn.append("【本轮动态补检技能（话题变化触发）】\n" + P.fmt_skills(dynamic_skills))
        if dynamic_manuals:
            per_turn.append("【本轮动态补检手册】\n" + P.fmt_manuals(dynamic_manuals))
        if evolved_skills:
            per_turn.append("【实践进化技能（PsychAgent SEE）】\n" + P.fmt_evolved_skills(evolved_skills))
        if pitfalls:
            per_turn.append("【督导避坑提醒（历史纠偏经验，务必避免重犯）】\n" + P.fmt_pitfalls(pitfalls))
        per_turn.append(P.fmt_time(sess, last.get("ended_at") if last else None))
        per_turn.append(P.EXEMPLAR_HEADER + "\n" + P.fmt_exemplars(exemplars))
        messages.append({"role": "system", "content": "\n\n".join(per_turn)})
        if not record_user:
            messages.append({"role": "user", "content": text})
        meta = {"clinical_state": cstate, "route": route, "dynamic_skills": dynamic_skills,
                "evolved_skills": evolved_skills, "pitfalls": pitfalls,
                "client_text": text if record_user else ""}
        return messages, crisis, cue_text, vcue_text, exemplars, meta

    def _respond(self, store: UserStore, sess: dict, text: str, record_user: bool, note: str = "",
                 voice_cues: dict | None = None, visual_cues: dict | None = None) -> dict:
        messages, crisis, cue_text, vcue_text, exemplars, meta = self._prepare(
            store, sess, text, record_user, note, voice_cues, visual_cues)
        attempts = []
        draft = parse_reply(self.llm.chat(self.cfg["main_model"], messages, self.cfg["main_temperature"]))
        for i in range(self.cfg["max_revisions"] + 1):
            verdict = self._critique(sess, draft, cue_text, vcue_text, crisis_level=crisis["level"])
            attempts.append({"draft": draft, "verdict": verdict})
            if verdict["pass"] or i == self.cfg["max_revisions"]:
                break
            revise = P.REVISE_NOTE.format(draft=draft["reply"], failed="；".join(verdict["failed"]),
                                          advice=verdict.get("advice", ""))
            draft = parse_reply(self.llm.chat(self.cfg["main_model"],
                                              messages + [{"role": "user", "content": revise}],
                                              self.cfg["main_temperature"]))
        return self._finish(store, sess, attempts, crisis, cue_text, exemplars, voice_cues, visual_cues, meta=meta)

    @staticmethod
    def _apply_safety_fallback(attempts: list, crisis: dict) -> tuple[str, bool]:
        final = attempts[-1]["draft"]
        last_verdict = attempts[-1]["verdict"]
        is_crisis = crisis["level"] in ("high", "medium") or final["risk"].startswith("高")
        a6_failed = not last_verdict["pass"] and any("A6" in str(f) for f in last_verdict.get("failed", []))
        high_unsafe = crisis["level"] == "high" and not code_crisis_reply_ok(final["reply"])
        if is_crisis and (a6_failed or high_unsafe):
            return CRISIS_FALLBACK_REPLY, True
        return final["reply"], False

    def _finish(self, store: UserStore, sess: dict, attempts: list, crisis: dict, cue_text: str,
                exemplars: list, voice_cues: dict | None, visual_cues: dict | None = None,
                meta: dict | None = None) -> dict:
        """定稿：安全兜底判断、热线判断、记录逐字稿、轨迹日志、存档、组装返回。流式和非流式共用。"""
        meta = meta or {}
        final = attempts[-1]["draft"]
        reply, safety_fallback = self._apply_safety_fallback(attempts, crisis)
        crisis_hits = crisis["hits"]
        # 热线单独存放、不进模型看到的历史（否则模型会照抄，越积越多）。
        # 出现高/中危词或触发安全兜底必定显示；只有模型判断高风险时，最近 6 句咨询师发言里显示过就不重复
        recent = [t for t in sess["transcript"] if t["role"] == "counselor"][-6:]
        show_hotline = (
            crisis["level"] in ("high", "medium")
            or safety_fallback
            or (final["risk"].startswith("高") and not any(t.get("hotline") for t in recent))
        )
        sess["transcript"].append({"role": "counselor", "text": reply, "hotline": show_hotline,
                                   "think": {k: final[k] for k in THINK_FIELDS}, "time": _now()})
        sess.setdefault("flags", [])
        if crisis["level"] in ("high", "medium") or final["risk"].startswith("高") or safety_fallback:
            sess["flags"].append({"turn": len(sess["transcript"]) - 1, "crisis_level": crisis["level"],
                                  "crisis_words": crisis_hits, "risk": final["risk"],
                                  "safety_fallback": safety_fallback})
        store.save_session(sess)
        log_turn_trajectory(store, sess, meta.get("client_text", ""), attempts, reply, safety_fallback, self.cfg)
        if self.cfg.get("enable_pitfall_memory", True):
            PitfallStore(store.dir).record_from_attempts(attempts, reply, int(sess.get("session_number") or 1))
        vcue_text = (visual_cues or {}).get("summary", "").strip()[:300]
        return {"reply": reply, "hotline": HOTLINE_TEXT if show_hotline else "", "inspector": {
            "think": {k: final[k] for k in ("assessment", "client_state", "skill", "strategy", "risk")},
            "crisis_level": crisis["level"], "crisis_words": crisis_hits,
            "hotline_shown": show_hotline, "safety_fallback": safety_fallback,
            "clinical_state": meta.get("clinical_state"),
            "router": meta.get("route"),
            "dynamic_skills": [{"skill_id": s.get("skill_id"), "name": s.get("name")}
                               for s in (meta.get("dynamic_skills") or [])],
            "evolved_skills": [{"skill_id": s.get("skill_id"), "name": s.get("name"), "meta": s.get("meta")}
                               for s in (meta.get("evolved_skills") or [])],
            "pitfalls": [{"rule_id": p.get("rule_id"), "count": p.get("count"), "lesson": p.get("lesson")}
                         for p in (meta.get("pitfalls") or [])],
            "voice_cues": (voice_cues if cue_text else None),
            "visual_cues": (visual_cues if vcue_text else None),
            "attempts": [{"reply": a["draft"]["reply"], "verdict": a["verdict"]} for a in attempts],
            "exemplars": [{"case": e["case"], "session": e["session"], "client": e["client"][:120],
                           "reply": e["reply"][:160]} for e in exemplars],
            "usage": dict(self.llm.usage)}}

    # ---------- 每轮（流式：打字聊天和语音通话走这里） ----------
    def turn_stream(self, user: str, text: str, note: str = "", voice_cues: dict | None = None,
                    visual_cues: dict | None = None, voice=None, tts_opts: dict | None = None, want_audio: bool = True):
        store = UserStore(user, self.users_root)
        n = store.state()["active_session"]
        if not n:
            raise RuntimeError("没有进行中的会谈，请先开始会谈")
        yield from self._respond_stream(store, store.session(n), text.strip(), record_user=True, note=note,
                                        voice_cues=voice_cues, visual_cues=visual_cues,
                                        voice=voice, tts_opts=tts_opts, want_audio=want_audio)

    @staticmethod
    def _tts(voice, text: str, opts: dict | None, emotion_hint: str | None = None) -> bytes:
        opts = opts or {}
        if emotion_hint:
            try:
                return voice.tts(text, voice=opts.get("voice"), speed=opts.get("speed"),
                                 style=opts.get("style"), emotion_hint=emotion_hint)
            except TypeError:
                pass
        return voice.tts(text, voice=opts.get("voice"), speed=opts.get("speed"), style=opts.get("style"))

    def _respond_stream(self, store: UserStore, sess: dict, text: str, record_user: bool, note: str = "",
                        voice_cues: dict | None = None, visual_cues: dict | None = None,
                        voice=None, tts_opts: dict | None = None, want_audio: bool = True):
        """事件流：backchannel(可选) → status(drafting/critique/revising) → revised（退回清空）→ delta（默认过审后才发）→ audio（过审后才发）→ done。
        关键不变量：默认 stream_unvetted_draft=False 时，文本与音频都在督导通过后才发出；合成可以投机，输出必须有门。"""
        t0 = time.perf_counter()
        messages, crisis, cue_text, vcue_text, exemplars, meta = self._prepare(
            store, sess, text, record_user, note, voice_cues, visual_cues)
        stream_unvetted = bool(self.cfg.get("stream_unvetted_draft", False))
        audio_on = bool(want_audio and voice is not None)
        route = meta.get("route") or {}
        cstate = meta.get("clinical_state") or {}
        pre_hint = derive_tts_emotion_hint(None, crisis["level"], route.get("mode", ""))

        # Phase 4：长段语音发言时先发轻量倾听承接语（快慢双系统）
        if (record_user and audio_on and self.cfg.get("enable_backchannel", True)
                and len(text) >= int(self.cfg.get("backchannel_min_chars", 25))):
            bc_text = pick_backchannel(crisis["level"], route.get("mode", ""), int(cstate.get("arousal", 5)))
            try:
                bc_bytes = self._tts(voice, bc_text, tts_opts, emotion_hint=pre_hint or "语气温和轻声")
                if bc_bytes:
                    yield {"type": "backchannel", "text": bc_text, "b64": base64.b64encode(bc_bytes).decode()}
            except Exception as e:
                log_event("backchannel_error", error=str(e)[:120])

        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tts") if audio_on else None
        jobs = []          # 当前这一版的句级 TTS 任务
        vetted_pieces = []
        attempts = []
        try:
            for i in range(self.cfg["max_revisions"] + 1):
                if i:
                    yield {"type": "status", "stage": "revising"}
                    yield {"type": "revised"}
                rs = ReplyStream()
                first = True
                drafting_sent = False
                vetted_pieces = []
                ts = time.perf_counter()
                for delta in self.llm.chat_stream(self.cfg["main_model"], messages, self.cfg["main_temperature"]):
                    if first:
                        log_event("llm_first_content", ms=round((time.perf_counter() - ts) * 1000))
                        first = False
                    for piece in rs.feed(delta):
                        if not drafting_sent:
                            yield {"type": "status", "stage": "drafting"}
                            drafting_sent = True
                        vetted_pieces.append(piece)
                        if stream_unvetted:
                            yield {"type": "delta", "text": piece}
                        if audio_on:
                            jobs.append(pool.submit(self._tts, voice, piece, tts_opts, pre_hint))
                for piece in rs.close():
                    if not drafting_sent:
                        yield {"type": "status", "stage": "drafting"}
                        drafting_sent = True
                    vetted_pieces.append(piece)
                    if stream_unvetted:
                        yield {"type": "delta", "text": piece}
                    if audio_on:
                        jobs.append(pool.submit(self._tts, voice, piece, tts_opts, pre_hint))
                draft = parse_reply(rs.raw)
                yield {"type": "status", "stage": "critique"}
                # 督导在这里跑，句级 TTS 同时在线程池里合成——两者并行
                verdict = self._critique(sess, draft, cue_text, vcue_text, crisis_level=crisis["level"])
                attempts.append({"draft": draft, "verdict": verdict})
                if verdict["pass"] or i == self.cfg["max_revisions"]:
                    break
                for f in jobs:
                    f.cancel()
                jobs = []      # 这一版被退回：音频全部作废
                revise = P.REVISE_NOTE.format(draft=draft["reply"], failed="；".join(verdict["failed"]),
                                              advice=verdict.get("advice", ""))
                messages = messages + [{"role": "user", "content": revise}]

            payload = self._finish(store, sess, attempts, crisis, cue_text, exemplars, voice_cues, visual_cues, meta=meta)
            fallback_used = bool(payload["inspector"].get("safety_fallback"))
            final_hint = derive_tts_emotion_hint(payload["inspector"].get("think"), crisis["level"], route.get("mode", ""))
            if not stream_unvetted:
                emit_pieces = [payload["reply"]] if fallback_used else (vetted_pieces or [payload["reply"]])
                for p in emit_pieces:
                    if p:
                        yield {"type": "delta", "text": p}
            if audio_on:
                if fallback_used:
                    for f in jobs:
                        f.cancel()
                    jobs = [pool.submit(self._tts, voice, payload["reply"], tts_opts, final_hint)]
                chunks, ok = [], True
                for f in jobs:
                    try:
                        b = f.result()
                        if b:
                            chunks.append(b)
                    except Exception as e:
                        log_event("tts_chunk_error", error=str(e)[:200])
                        ok = False
                        break
                if ok and payload["hotline"]:
                    try:
                        chunks.append(self._tts(voice, SPOKEN_HOTLINE, tts_opts, final_hint))
                    except Exception as e:
                        log_event("tts_chunk_error", error=str(e)[:200], hotline=True)
                        ok = False
                if ok:
                    for k, b in enumerate(chunks):
                        yield {"type": "audio", "i": k, "b64": base64.b64encode(b).decode()}
                else:
                    yield {"type": "audio_failed"}   # 前端回退：整段走老的 /api/voice/tts
            log_event("turn_stream", ms=round((time.perf_counter() - t0) * 1000),
                      revisions=len(attempts) - 1, audio=audio_on, sentences=len(jobs))
            yield {"type": "done", **payload}
        finally:
            if pool:
                pool.shutdown(wait=False)

    def _pick_exemplars(self, text: str, stage: str, opening: bool,
                        theory: str = "CBT", prev_client_texts: list[str] | None = None) -> list[dict]:
        k, ex = self.cfg["exemplars_per_turn"], self.exclude_cases
        use_rr = bool(self.cfg.get("enable_rerank", True)) and not opening
        if opening:
            hits = self.ix.exemplars.search(
                "你好 欢迎 开始 会谈 回顾 上周",
                k=k * 3,
                where=lambda d: d.get("theory", "CBT") == theory and d["position"] == "开场" and d["case"] not in ex,
            )
            boosted = [(score * (1.15 if d.get("stage") == stage else 1.0), d) for score, d in hits]
            boosted.sort(key=lambda x: -x[0])
            return [d for _, d in boosted[:k]]
        ctx = " ".join((prev_client_texts or [])[-2:])
        query = f"{text} {text} {ctx}".strip()
        rr_fn = lambda d: f"来访者：{d.get('client', '')}｜策略：{d.get('strategy', '')}｜回复：{d.get('reply', '')}"
        if isinstance(self.ix.exemplars, HybridIndex) and use_rr and self.ix.exemplars.reranker is not None:
            hits = self.ix.exemplars.search(
                query,
                k=k,
                where=lambda d: d.get("theory", "CBT") == theory and d["case"] not in ex,
                use_rerank=True,
                rerank_text_fn=rr_fn,
            )
            return [d for _, d in hits]
        hits = self.ix.exemplars.search(
            query,
            k=k * 3,
            where=lambda d: d.get("theory", "CBT") == theory and d["case"] not in ex,
        )
        # 同阶段给予软加权（1.15x），仍保留跨阶段内容自适应召回
        boosted = [(score * (1.15 if d.get("stage") == stage else 1.0), d) for score, d in hits]
        boosted.sort(key=lambda x: -x[0])
        return [d for _, d in boosted[:k]]

    def _history_messages(self, sess: dict) -> list[dict]:
        # history_messages=0 → 全量历史（无损，不压缩）；正数 = 只取最近 N 条（旧行为，评测可调）
        k = self.cfg.get("history_messages") or 0
        transcript = sess["transcript"][-k:] if k else sess["transcript"]
        msgs = []
        for t in transcript:
            role = "user" if t["role"] == "client" else "assistant"
            msgs.append({"role": role, "content": t["text"].replace(HOTLINE_TEXT, "").strip()})   # 兼容旧记录
        return msgs

    def _critique(self, sess: dict, draft: dict, cue_text: str = "", visual_cue_text: str = "",
                  crisis_level: str = "none") -> dict:
        # 先用代码查"最多一个问题"，省得为这种问题再请督导
        if count_questions(draft["reply"]) > 1:
            return {"pass": False, "severity": "hard", "failed": ["A1：问了不止一个问题"],
                    "advice": "只保留最关键的一个问题。", "by": "code"}
        if not draft["reply"]:
            return {"pass": False, "severity": "hard", "failed": ["格式：没有回复内容"],
                    "advice": "按格式先写思考字段，再用 <reply></reply> 写回复。", "by": "code"}
        agenda = sess["agenda"]
        theory = agenda.get("theory_select", "CBT")
        recent = "\n".join(f"{'来访者' if t['role'] == 'client' else '咨询师'}：{t['text']}"
                           for t in sess["transcript"][-6:])
        user_msg = f"【最近的对话】\n{recent or '（会谈刚开始）'}\n\n【待审查的咨询师回复】\n{draft['reply']}\n\n【咨询师的思考】\n{draft['strategy']}"
        if cue_text:
            user_msg += f"\n\n【咨询师拿到的声音线索】\n{cue_text}"
        if visual_cue_text:
            user_msg += f"\n\n【咨询师拿到的视觉线索】\n{visual_cue_text}"
        try:
            raw = self.llm.chat(self.cfg["critic_model"], [
                {"role": "system", "content": P.CRITIC_SYSTEM.format(
                    theory_name=P.THEORY_NAMES[theory], stage=sess["stage"], stage_title=agenda.get("stage_title", ""))},
                {"role": "user", "content": user_msg}], self.cfg["critic_temperature"], json_mode=True,
                thinking=self.cfg.get("critic_enable_thinking", False),
                thinking_budget=self.cfg.get("critic_thinking_budget"),
                use_critic_client=True)
            v = parse_json(raw)
            failed = v.get("failed") or []
            severity = str(v.get("severity") or "").strip().lower()
            passed = bool(v.get("pass"))
            downgraded = False
            # 软性建议且未触犯任何 A 类硬红线 → 放行，避免无谓重写拖慢语音交互
            if not passed and severity == "soft" and not any(str(f).strip().startswith("A") for f in failed):
                passed = True
                downgraded = True
            out = {"pass": passed, "severity": severity or ("none" if passed else "hard"),
                   "failed": failed, "advice": v.get("advice", ""), "by": "critic"}
            if downgraded:
                out["downgraded_soft"] = True
            return out
        except Exception as e:      # 常规对话督导失败不阻塞；危机回合走代码安全校验
            if crisis_level in ("high", "medium") or draft.get("risk", "").startswith("高"):
                if not code_crisis_reply_ok(draft["reply"]):
                    return {"pass": False, "severity": "hard",
                            "failed": ["A6：督导异常且安全回复未通过代码校验"],
                            "advice": "请平静、直接地表达关心并询问来访者当下的安全状况。", "by": "safety_guard"}
            return {"pass": True, "severity": "none", "failed": [], "advice": f"督导调用失败：{e}", "by": "error"}

    # ---------- 会谈结束 ----------
    def end(self, user: str) -> dict:
        store = UserStore(user, self.users_root)
        state = store.state()
        n = state["active_session"]
        if not n:
            raise RuntimeError("没有进行中的会谈")
        sess = store.session(n)
        agenda, theory = sess["agenda"], sess["agenda"].get("theory_select", "CBT")
        transcript = "\n".join(f"{'来访者' if t['role'] == 'client' else '咨询师'}：{t['text']}" for t in sess["transcript"])

        # 总结和档案更新互不依赖，并行跑（各是一次大调用，串行会白等一倍）
        sum_msgs = [
            {"role": "system", "content": P.SUMMARY_SYSTEM.format(
                session_number=n, stage=sess["stage"], theory_name=P.THEORY_NAMES[theory],
                stage_title=agenda.get("stage_title", ""), objectives=P.fmt_objectives(agenda))},
            {"role": "user", "content": f"【个案档案】\n{P.fmt_json(store.profile())}\n\n【以往会谈】\n"
                                        f"{P.fmt_history(store.all_summaries())}\n\n【本次逐字稿】\n{transcript}"}]
        prof_msgs = [
            {"role": "system", "content": P.memory_system()},
            {"role": "user", "content": f"【旧档案】\n{P.fmt_json(store.profile())}\n\n【本次逐字稿】\n{transcript}"}]
        end_thinking = self.cfg.get("end_enable_thinking", False)
        end_budget = self.cfg.get("end_thinking_budget")
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="end") as pool:
            f_sum = pool.submit(self.llm.chat, self.cfg["main_model"], sum_msgs, 0.2, True,
                                end_thinking, end_budget)
            f_prof = pool.submit(self.llm.chat, self.cfg["main_model"], prof_msgs, 0.0, True,
                                 end_thinking, end_budget)
            summary, raw_profile_update = parse_json(f_sum.result()), parse_json(f_prof.result())
        new_profile = apply_profile_patch(store.profile(), raw_profile_update, n)
        store.save_profile(new_profile)

        # Phase 5：PsychAgent SEE 会谈后提炼实践有效原子技能入树
        evolved = extract_evolved_skills(self.llm, self.cfg, sess, store)

        if n == 1:
            plan = parse_json(self.llm.chat(self.cfg["main_model"], [
                {"role": "system", "content": P.PLAN_SYSTEM},
                {"role": "user", "content": f"【个案档案】\n{P.fmt_json(new_profile)}\n\n【第 1 次会谈总结】\n{P.fmt_json(summary)}"}],
                temperature=0.3, json_mode=True, thinking=end_thinking, thinking_budget=end_budget))
            store.save_plan(plan)

        sess["summary"], sess["status"], sess["ended_at"] = summary, "done", _now()
        sess["duration_minutes"] = max(0, round((datetime.fromisoformat(sess["ended_at"])
                                                 - datetime.fromisoformat(sess["started_at"])).total_seconds() / 60))
        store.save_session(sess)
        advanced = bool(summary.get("progress", {}).get("advance_stage")) and state["stage_index"] < len(STAGES) - 1
        if advanced:
            state["stage_index"] += 1
        state["sessions_done"], state["active_session"] = n, None
        store.save_state(state)
        return {"summary": summary, "stage_advanced": advanced, "next_stage": STAGES[state["stage_index"]],
                "evolved_skills_added": len(evolved), "usage": dict(self.llm.usage)}

    def pregen_next(self, user: str) -> dict:
        """预生成下次会谈的议程。由前端在结束会谈后后台触发（趁用户看小结的时间跑），
        不占结束流程的等待。用户已经开始了下次会谈、或状态已变，就跳过（start 会等待并复用在途任务）。"""
        store = UserStore(user, self.users_root)
        state = store.state()
        n = state["sessions_done"]
        if state["active_session"] or not n:
            return {"ok": False, "reason": "没有可预生成的下次会谈"}
        next_n, next_stage = n + 1, STAGES[state["stage_index"]]
        key = (store.dir.name, next_n, next_stage)
        with self._pregen_lock:
            if key in self._pregen_inflight:
                return {"ok": False, "reason": "正在预生成中"}
            slot = {"event": threading.Event(), "agenda": None}
            self._pregen_inflight[key] = slot
        try:
            agenda = self._make_agenda(store, next_n, next_stage, is_pregen=True)
            slot["agenda"] = agenda
            fresh = store.state()      # 生成期间用户可能已开始下次会谈：写前再核一次
            if fresh["active_session"] or fresh["sessions_done"] != n:
                return {"ok": False, "reason": "状态已变化，跳过"}
            fresh["next_agenda"] = {"for_session": next_n, "stage": next_stage, "agenda": agenda}
            store.save_state(fresh)
            log_event("agenda", source="pregen", session=next_n)
            return {"ok": True, "session": next_n}
        finally:
            slot["event"].set()
            with self._pregen_lock:
                self._pregen_inflight.pop(key, None)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
