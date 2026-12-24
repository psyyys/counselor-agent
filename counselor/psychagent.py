"""Phase 5：PsychAgent 核心架构落地（MAPE 增量证据记忆 + SEE 四层技能树 + RIE 就绪轨迹日志）。

参考：ECNU-ICALK/PsychAgent（2026）：
1. MAPE（Memory-Augmented Planning Engine）：证据链增量 Patch 更新个案档案，追踪核心信念强度变化，防止覆写失忆。
2. SEE（Skill Evolution Engine）：四层层级技能树 Paradigm(theory) -> Stage -> Meta -> Atomic Action Rule。
3. RIE-Ready Trajectory Logging：每轮定稿记录 (chosen_reply, rejected_replies, clinical_state, reward_tag) 到 trajectories.jsonl。
"""
import json
import math
import re
from datetime import datetime
from pathlib import Path

from . import prompts as P
from .llm import parse_json
from .memory import STAGES, empty_profile
from .retrieval import BM25Index

MAX_LIST_ITEMS = 12
VALID_STRENGTHS = ("强烈", "中等", "松动中", "已重构")


def _norm(s: str) -> str:
    return re.sub(r"\W+", "", str(s or "").lower())


def _dedupe_strs(items: list, limit: int = MAX_LIST_ITEMS) -> list[str]:
    seen, out = set(), []
    for x in items:
        s = str(x or "").strip()
        if not s:
            continue
        k = _norm(s) or s
        if k not in seen:
            seen.add(k)
            out.append(s)
        if len(out) >= limit:
            break
    return out


def _merge_belief_history(profile: dict, belief_updates: list[dict], session_number: int):
    hist = list(profile.get("belief_history") or [])
    by_key = {_norm(h.get("belief", "")): h for h in hist if isinstance(h, dict) and h.get("belief")}
    for b in belief_updates:
        if isinstance(b, str):
            b = {"belief": b, "strength": "中等", "evidence": ""}
        if not isinstance(b, dict):
            continue
        text = str(b.get("belief") or "").strip()
        if not text:
            continue
        strength = b.get("strength") if b.get("strength") in VALID_STRENGTHS else "中等"
        evidence = str(b.get("evidence") or "").strip()[:200]
        key = _norm(text)
        if key in by_key:
            entry = by_key[key]
            entry["strength"] = strength
            entry["last_session"] = session_number
            if evidence:
                entry["evidence"] = evidence
        else:
            entry = {
                "belief": text,
                "strength": strength,
                "first_session": session_number,
                "last_session": session_number,
                "evidence": evidence,
            }
            hist.append(entry)
            by_key[key] = entry
    profile["belief_history"] = hist[:MAX_LIST_ITEMS]


def apply_profile_patch(old_profile: dict | None, update: dict | None, session_number: int = 1) -> dict:
    """MAPE 增量 Patch 更新个案档案；完全兼容旧版全量档案 JSON 输出。"""
    base = empty_profile()
    old = old_profile or {}
    for k, v in old.items():
        if k == "static_traits" and isinstance(v, dict):
            base["static_traits"].update({sk: sv for sk, sv in v.items() if sv})
        else:
            base[k] = v
    if not isinstance(update, dict):
        return base

    is_patch = any(k in update for k in (
        "static_traits_updates", "add_growth", "add_beliefs", "update_beliefs", "add_situations"
    ))

    if not is_patch:
        # 兼容旧格式全量档案，同时保护非空旧字段不被静默抹除
        new_st = update.get("static_traits")
        if isinstance(new_st, dict):
            for k, v in new_st.items():
                if v:
                    base["static_traits"][k] = v
        for k in ("main_problem", "topic", "core_demands"):
            if update.get(k):
                base[k] = update[k]
        base["growth_experiences"] = _dedupe_strs(
            list(base.get("growth_experiences") or []) + list(update.get("growth_experiences") or [])
        )
        new_beliefs = list(update.get("core_beliefs") or [])
        base["core_beliefs"] = _dedupe_strs(list(base.get("core_beliefs") or []) + new_beliefs)
        if new_beliefs:
            _merge_belief_history(base, new_beliefs, session_number)
        sits = list(base.get("special_situations") or [])
        seen_ev = {_norm(s.get("event", "")) for s in sits if isinstance(s, dict)}
        for s in update.get("special_situations") or []:
            if isinstance(s, dict) and s.get("event"):
                ek = _norm(s["event"])
                if ek not in seen_ev:
                    sits.append(s)
                    seen_ev.add(ek)
        base["special_situations"] = sits[:MAX_LIST_ITEMS]
        return base

    # 增量 Patch 模式
    st_upd = update.get("static_traits_updates") or {}
    if isinstance(st_upd, dict):
        for k, v in st_upd.items():
            if v and k in base["static_traits"]:
                base["static_traits"][k] = v
    for k in ("main_problem", "topic", "core_demands"):
        if update.get(k):
            base[k] = update[k]
    if update.get("add_growth"):
        base["growth_experiences"] = _dedupe_strs(
            list(base.get("growth_experiences") or []) + list(update["add_growth"])
        )
    added_beliefs = list(update.get("add_beliefs") or [])
    upd_beliefs = list(update.get("update_beliefs") or [])
    if added_beliefs:
        base["core_beliefs"] = _dedupe_strs(list(base.get("core_beliefs") or []) + added_beliefs)
        _merge_belief_history(base, added_beliefs, session_number)
    if upd_beliefs:
        _merge_belief_history(base, upd_beliefs, session_number)
        base["core_beliefs"] = _dedupe_strs(
            list(base.get("core_beliefs") or [])
            + [b.get("belief", "") for b in upd_beliefs if isinstance(b, dict)]
        )
    if update.get("add_situations"):
        sits = list(base.get("special_situations") or [])
        by_ev = {_norm(s.get("event", "")): s for s in sits if isinstance(s, dict) and s.get("event")}
        for s in update["add_situations"]:
            if not isinstance(s, dict) or not s.get("event"):
                continue
            ek = _norm(s["event"])
            if ek in by_ev:
                for fk in ("conditional_assumptions", "compensatory_strategies", "automatic_thoughts", "cognitive_pattern"):
                    if s.get(fk):
                        by_ev[ek][fk] = s[fk]
            else:
                sits.append(s)
                by_ev[ek] = s
        base["special_situations"] = sits[:MAX_LIST_ITEMS]
    return base


class SkillTreeStore:
    """PsychAgent SEE 四层层级技能树存储：theory(Paradigm) -> stage -> meta -> atomic action_rule。"""

    def __init__(self, user_dir: Path, filename: str = "evolved_skills.json"):
        self.path = Path(user_dir) / filename

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save(self, skills: list[dict]):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(skills, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def merge(self, new_skills: list[dict], session_number: int) -> list[dict]:
        existing = self.load()
        index = {
            (s.get("theory", "CBT"), s.get("meta", ""), _norm(s.get("name", ""))): s
            for s in existing
        }
        changed = []
        for raw in new_skills or []:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "").strip()
            action_rule = str(raw.get("action_rule") or raw.get("description") or "").strip()
            if not name or not action_rule:
                continue
            theory = str(raw.get("theory") or "CBT").upper()
            stage = str(raw.get("stage") or STAGES[1])
            if stage not in STAGES:
                stage = STAGES[1]
            meta = str(raw.get("meta") or "实践经验").strip()
            key = (theory, meta, _norm(name))
            ev_item = {"session": session_number, "evidence": str(raw.get("evidence") or "")[:200]}
            if key in index:
                sk = index[key]
                sk["success_count"] = int(sk.get("success_count", 1)) + 1
                sk["last_session"] = session_number
                if len(action_rule) > len(sk.get("action_rule", "")):
                    sk["action_rule"] = action_rule
                evs = list(sk.get("evidences") or [])
                if ev_item["evidence"]:
                    evs.append(ev_item)
                sk["evidences"] = evs[-5:]
                changed.append(sk)
            else:
                sk = {
                    "skill_id": f"EVOL{len(existing) + 1:04d}",
                    "theory": theory,
                    "stage": stage,
                    "meta": meta,
                    "name": name,
                    "action_rule": action_rule,
                    "when_to_use": str(raw.get("when_to_use") or "").strip(),
                    "trigger": str(raw.get("trigger") or "").strip(),
                    "success_count": 1,
                    "first_session": session_number,
                    "last_session": session_number,
                    "evidences": [ev_item] if ev_item["evidence"] else [],
                }
                existing.append(sk)
                index[key] = sk
                changed.append(sk)
        if changed:
            self._save(existing)
        return changed

    def retrieve(self, query: str, theory: str, stage: str = "", k: int = 3) -> list[dict]:
        skills = [s for s in self.load() if s.get("theory", "CBT") == theory]
        if not skills or not query.strip():
            return []
        texts = [
            f"{s.get('name', '')} {s.get('meta', '')} {s.get('action_rule', '')} "
            f"{s.get('when_to_use', '')} {s.get('trigger', '')}"
            for s in skills
        ]
        ix = BM25Index(skills, texts)
        hits = ix.search(query, k=max(k * 2, 6))
        boosted = []
        for score, s in hits:
            st_mult = 1.15 if stage and s.get("stage") == stage else 1.0
            succ_mult = 1.0 + 0.1 * math.log1p(int(s.get("success_count", 1)))
            boosted.append((score * st_mult * succ_mult, s))
        boosted.sort(key=lambda x: -x[0])
        return [s for _, s in boosted[:k]]

    def as_hierarchy(self) -> dict:
        """返回四层层级树：{theory: {stage: {meta: [atomic skills]}}}"""
        tree: dict = {}
        for s in self.load():
            th = s.get("theory", "CBT")
            st = s.get("stage", STAGES[1])
            mt = s.get("meta", "实践经验")
            tree.setdefault(th, {}).setdefault(st, {}).setdefault(mt, []).append(s)
        return tree


def extract_evolved_skills(llm, cfg: dict, sess: dict, store) -> list[dict]:
    """会谈结束后从本次逐字稿中提炼 0–3 条有效实践技能并合并进层级技能树。"""
    if not cfg.get("enable_skill_evolution", True):
        return []
    transcript = sess.get("transcript") or []
    if len(transcript) < 2:
        return []
    theory = (sess.get("agenda") or {}).get("theory_select", "CBT")
    stage = sess.get("stage", STAGES[1])
    diag = "\n".join(
        f"{'来访者' if t['role'] == 'client' else '咨询师'}：{t['text']}"
        for t in transcript[-24:]
    )
    try:
        raw = llm.chat(
            cfg["main_model"],
            [
                {"role": "system", "content": P.SKILL_EVOLUTION_SYSTEM.format(
                    theory_name=P.THEORY_NAMES.get(theory, theory),
                    stage=stage,
                    stages="、".join(STAGES),
                )},
                {"role": "user", "content": f"【本次逐字稿片段】\n{diag}"},
            ],
            temperature=0.2,
            json_mode=True,
            thinking=cfg.get("end_enable_thinking", False),
            thinking_budget=cfg.get("end_thinking_budget"),
        )
        data = parse_json(raw)
        items = data.get("evolved_skills") or []
        if not isinstance(items, list):
            return []
        for it in items:
            if isinstance(it, dict):
                it.setdefault("theory", theory)
                it.setdefault("stage", stage)
        return SkillTreeStore(store.dir).merge(items[:3], int(sess.get("session_number", 1)))
    except Exception:
        return []


def log_turn_trajectory(store, sess: dict, client_text: str, attempts: list,
                        chosen_reply: str, safety_fallback: bool, cfg: dict):
    """RIE 就绪轨迹日志：把每轮定稿、退回草稿与临床状态追加到 trajectories.jsonl。"""
    if not cfg.get("enable_trajectory_log", True):
        return
    try:
        final = attempts[-1]["draft"]
        verdict = attempts[-1]["verdict"]
        rejected = [a["draft"]["reply"] for a in attempts[:-1] if a.get("draft", {}).get("reply")]
        if safety_fallback:
            reward_tag = "safety_fallback"
        elif rejected:
            reward_tag = "critic_refined"
        else:
            reward_tag = "accepted_first_try"
        rec = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "session_number": sess.get("session_number"),
            "turn_index": len(sess.get("transcript") or []),
            "theory": (sess.get("agenda") or {}).get("theory_select", "CBT"),
            "stage": sess.get("stage", ""),
            "clinical_state": sess.get("clinical_state"),
            "client_text": client_text,
            "think": final.get("strategy", ""),
            "chosen_reply": chosen_reply,
            "rejected_replies": rejected,
            "verdict": verdict,
            "safety_fallback": bool(safety_fallback),
            "reward_tag": reward_tag,
        }
        path = Path(store.dir) / "trajectories.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


_RULE_ID_RE = re.compile(r"^([AB]\d+)")


class PitfallStore:
    """督导避坑经验库（反向纠偏 Few-shot）：沉淀高频被退回草稿与改写对比，预防重犯。"""

    def __init__(self, user_dir: Path, filename: str = "pitfalls.json"):
        self.path = Path(user_dir) / filename

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save(self, items: list[dict]):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def merge_entries(self, new_entries: list[dict], session_number: int) -> list[dict]:
        existing = self.load()
        index = {(p.get("rule_id", "GEN"), _norm(p.get("lesson", ""))): p for p in existing}
        changed = []
        for raw in new_entries or []:
            if not isinstance(raw, dict):
                continue
            rule_label = str(raw.get("rule_label") or raw.get("lesson") or "").strip()
            lesson = str(raw.get("lesson") or rule_label).strip()[:160]
            if not lesson:
                continue
            m = _RULE_ID_RE.match(str(raw.get("rule_id") or rule_label).strip())
            rule_id = m.group(1) if m else str(raw.get("rule_id") or "GEN").strip()[:10]
            key = (rule_id, _norm(lesson))
            bad_ex = str(raw.get("bad_example") or "").strip()[:120]
            good_ex = str(raw.get("good_example") or "").strip()[:160]
            if key in index:
                p = index[key]
                p["count"] = int(p.get("count", 1)) + 1
                p["last_session"] = session_number
                if bad_ex:
                    p["bad_example"] = bad_ex
                if good_ex:
                    p["good_example"] = good_ex
                changed.append(p)
            else:
                p = {
                    "pitfall_id": f"PIT{len(existing) + 1:04d}",
                    "rule_id": rule_id,
                    "rule_label": rule_label[:80],
                    "lesson": lesson,
                    "bad_example": bad_ex,
                    "good_example": good_ex,
                    "count": 1,
                    "last_session": session_number,
                }
                existing.append(p)
                index[key] = p
                changed.append(p)
        if changed:
            existing.sort(key=lambda x: (-int(x.get("count", 1)), -int(x.get("last_session", 0))))
            self._save(existing[:20])
        return changed

    def record_from_attempts(self, attempts: list, chosen_reply: str, session_number: int) -> list[dict]:
        entries = []
        for a in attempts[:-1]:
            v = a.get("verdict") or {}
            if v.get("pass") or v.get("downgraded_soft"):
                continue
            bad_reply = (a.get("draft") or {}).get("reply", "")
            failed_list = v.get("failed") or ["GEN：未通过督导"]
            advice = str(v.get("advice") or "").strip()
            for f in failed_list[:2]:
                f_str = str(f).strip()
                entries.append({
                    "rule_label": f_str,
                    "lesson": advice or f_str,
                    "bad_example": bad_reply,
                    "good_example": chosen_reply,
                })
        if not entries:
            return []
        return self.merge_entries(entries, session_number)

    def retrieve(self, query: str = "", k: int = 3) -> list[dict]:
        items = self.load()
        if not items:
            return []
        if not query.strip() or len(items) <= k:
            return sorted(items, key=lambda x: (-int(x.get("count", 1)), -int(x.get("last_session", 0))))[:k]
        texts = [f"{p.get('rule_id', '')} {p.get('rule_label', '')} {p.get('lesson', '')} {p.get('bad_example', '')}"
                 for p in items]
        ix = BM25Index(items, texts)
        rel = {id(d): s for s, d in ix.search(query, k=len(items))}
        ranked = sorted(
            items,
            key=lambda p: -(math.log1p(int(p.get("count", 1))) * 1.2 + rel.get(id(p), 0.0)),
        )
        return ranked[:k]

    def backfill_from_trajectories(self, user_dir: Path) -> int:
        tp = Path(user_dir) / "trajectories.jsonl"
        if not tp.exists():
            return 0
        count = 0
        for line in tp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("reward_tag") not in ("critic_refined", "safety_fallback"):
                continue
            rejected = rec.get("rejected_replies") or []
            if not rejected:
                continue
            verdict = rec.get("verdict") or {}
            failed = verdict.get("failed") or ["GEN：历史修订"]
            advice = str(verdict.get("advice") or "").strip()
            entries = [{
                "rule_label": str(failed[0]),
                "lesson": advice or str(failed[0]),
                "bad_example": str(rejected[0]),
                "good_example": str(rec.get("chosen_reply") or ""),
            }]
            self.merge_entries(entries, int(rec.get("session_number") or 1))
            count += 1
        return count

