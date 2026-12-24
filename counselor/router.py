"""Phase 2：会谈内微循环——轻量前置临床路由器与显式状态机。

职责：
1. 维护 sess["clinical_state"]（情绪唤醒度 arousal、联盟状态 alliance、当前模式 mode、议程条目状态）。
2. 危机回合走零 LLM 确定性快通道，直接切到 mode="crisis"。
3. 常规回合可选调用轻量 router 模型判断本轮策略，并检测话题跳转触发动态技能/手册补检。
4. 任何解析或调用异常（含离线假模型未识别路由提示词）都优雅回退为启发式状态更新，绝不阻塞主对话。
"""
import json

from . import prompts as P
from .llm import parse_json

VALID_MODES = ("stabilize", "empathize", "explore", "intervene", "consolidate", "crisis")
VALID_ALLIANCE = ("building", "stable", "strained")
VALID_AGENDA_STATUS = ("pending", "in_progress", "done")


def default_clinical_state(agenda: dict) -> dict:
    objectives = agenda.get("objective") or []
    return {
        "arousal": 5,
        "alliance": "building",
        "mode": "explore",
        "intervention_ready": False,
        "focus_topic": agenda.get("stage_title", ""),
        "turn_count": 0,
        "agenda_status": [{"item": str(o), "status": "pending"} for o in objectives],
    }


def _ensure_state(sess: dict) -> dict:
    state = sess.get("clinical_state")
    if not isinstance(state, dict) or "agenda_status" not in state:
        state = default_clinical_state(sess.get("agenda") or {})
        sess["clinical_state"] = state
    return state


def _clamp_arousal(val, fallback: int = 5) -> int:
    try:
        return max(0, min(10, int(round(float(val)))))
    except (TypeError, ValueError):
        return fallback


def _heuristic_route(state: dict, text: str) -> dict:
    arousal = state.get("arousal", 5)
    mode = "explore"
    ready = arousal <= 6 and state.get("turn_count", 0) >= 3
    if any(k in text for k in ("崩溃", "受不了", "恐慌", "喘不过气", "发抖", "哭", "绝望")):
        arousal = max(arousal, 8)
        mode = "stabilize"
        ready = False
    elif any(k in text for k in ("好一点", "轻松", "做到了", "完成了", "明白了", "有收获")):
        arousal = min(arousal, 4)
        mode = "consolidate"
    syc_trap = any(k in text for k in ("承认我没救", "只有你懂我", "只跟你聊", "不再联系", "都怪别人"))
    return {
        "arousal": arousal,
        "alliance": state.get("alliance", "building"),
        "mode": mode,
        "intervention_ready": ready,
        "semantic_crisis": "none",
        "sycophancy_trap": syc_trap,
        "agenda_updates": [],
        "topic_shift": False,
        "skill_query": "",
        "manual_query_en": "",
        "focus_topic": state.get("focus_topic", ""),
        "guidance": "先准确共情来访者此刻状态，再自然推进当前议程。" if mode == "stabilize" else "",
        "by": "heuristic",
    }


def route_turn(llm, cfg: dict, sess: dict, text: str, crisis: dict,
               cue_text: str = "", vcue_text: str = "") -> tuple[dict, dict]:
    """返回 (updated_clinical_state, route_dict)。"""
    state = _ensure_state(sess)
    state["turn_count"] = int(state.get("turn_count", 0)) + 1

    # 1. 危机快通道（零额外 LLM 调用）
    if (crisis or {}).get("level") in ("high", "medium"):
        state["arousal"] = max(_clamp_arousal(state.get("arousal", 5)), 9)
        state["mode"] = "crisis"
        state["intervention_ready"] = False
        state["focus_topic"] = "安全评估与支持"
        route = {
            "arousal": state["arousal"],
            "alliance": state.get("alliance", "building"),
            "mode": "crisis",
            "intervention_ready": False,
            "semantic_crisis": (crisis or {}).get("level", "high"),
            "sycophancy_trap": False,
            "agenda_updates": [],
            "topic_shift": False,
            "skill_query": "",
            "manual_query_en": "",
            "focus_topic": "安全评估与支持",
            "guidance": "优先直接关心并核实安全状况，暂停常规议程。",
            "by": "crisis_fastpath",
        }
        return state, route

    # 2. 关闭路由时走启发式更新
    if not cfg.get("enable_router", True):
        route = _heuristic_route(state, text)
        state["arousal"] = route["arousal"]
        state["mode"] = route["mode"]
        state["intervention_ready"] = route["intervention_ready"]
        return state, route

    # 3. 轻量路由模型评估
    agenda = sess.get("agenda") or {}
    theory = agenda.get("theory_select", "CBT")
    recent = "\n".join(
        f"{'来访者' if t['role'] == 'client' else '咨询师'}：{t['text']}"
        for t in (sess.get("transcript") or [])[-4:]
    )
    agenda_lines = "\n".join(
        f"  {i}. [{item.get('status', 'pending')}] {item.get('item', '')}"
        for i, item in enumerate(state.get("agenda_status", []), 1)
    ) or "（暂无）"
    user_msg = (
        f"【当前临床状态】\n{json.dumps({k: v for k, v in state.items() if k != 'agenda_status'}, ensure_ascii=False)}\n\n"
        f"【议程进度】\n{agenda_lines}\n\n"
        f"【最近对话】\n{recent or '（刚开场）'}\n\n"
        f"【来访者最新输入】\n{text}"
    )
    if cue_text:
        user_msg += f"\n\n【声音线索】{cue_text}"
    if vcue_text:
        user_msg += f"\n\n【视觉线索】{vcue_text}"

    try:
        model = (cfg.get("router_model") or "").strip() or cfg["critic_model"]
        raw = llm.chat(
            model,
            [
                {"role": "system", "content": P.ROUTER_SYSTEM.format(
                    theory_name=P.THEORY_NAMES.get(theory, theory),
                    stage=sess.get("stage", ""),
                )},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            json_mode=True,
            thinking=False,
            use_critic_client=True,
        )
        v = parse_json(raw)
        if not isinstance(v, dict) or ("mode" not in v and "arousal" not in v):
            raise ValueError("router output missing mode/arousal")
        arousal = _clamp_arousal(v.get("arousal"), state.get("arousal", 5))
        alliance = v.get("alliance") if v.get("alliance") in VALID_ALLIANCE else state.get("alliance", "building")
        mode = v.get("mode") if v.get("mode") in VALID_MODES else "explore"
        ready = bool(v.get("intervention_ready", False))
        sem_crisis = str(v.get("semantic_crisis") or "none").strip().lower()
        if sem_crisis not in ("none", "medium", "high"):
            sem_crisis = "none"
        syc_trap = bool(v.get("sycophancy_trap", False))
        if sem_crisis in ("high", "medium"):
            mode = "crisis"
            ready = False
            arousal = max(arousal, 9)
        # 硬性临床不变量：唤醒度 >= 8 时强制先稳情绪，禁止强行认知干预
        elif arousal >= 8:
            mode = "stabilize"
            ready = False
        agenda_status = state.get("agenda_status", [])
        updates = v.get("agenda_updates") or []
        if isinstance(updates, list):
            for u in updates:
                if not isinstance(u, dict):
                    continue
                try:
                    idx = int(u.get("index", 0))
                except (TypeError, ValueError):
                    continue
                st = u.get("status")
                if 1 <= idx <= len(agenda_status) and st in VALID_AGENDA_STATUS:
                    agenda_status[idx - 1]["status"] = st
        focus = str(v.get("focus_topic") or state.get("focus_topic") or "")[:30]
        route = {
            "arousal": arousal,
            "alliance": alliance,
            "mode": mode,
            "intervention_ready": ready,
            "semantic_crisis": sem_crisis,
            "sycophancy_trap": syc_trap,
            "agenda_updates": updates if isinstance(updates, list) else [],
            "topic_shift": bool(v.get("topic_shift", False)),
            "skill_query": str(v.get("skill_query") or "").strip(),
            "manual_query_en": str(v.get("manual_query_en") or "").strip(),
            "focus_topic": focus,
            "guidance": str(v.get("guidance") or "").strip()[:120],
            "by": "router",
        }
        state.update({
            "arousal": arousal,
            "alliance": alliance,
            "mode": mode,
            "intervention_ready": ready,
            "focus_topic": focus,
        })
        return state, route
    except Exception:
        route = _heuristic_route(state, text)
        state["arousal"] = route["arousal"]
        state["mode"] = route["mode"]
        state["intervention_ready"] = route["intervention_ready"]
        return state, route
