"""离线回溯历史会谈，初始化 PsychAgent SEE 技能树与督导避坑经验库（PitfallStore）。

用法：
    python -X utf8 -m counselor.bootstrap_psychagent <用户名> [--max-sessions 9]
"""
import argparse
import json

from .config import USERS_DIR, load_config
from .llm import LLM, parse_json
from .memory import STAGES, UserStore
from .psychagent import PitfallStore, SkillTreeStore, extract_evolved_skills

MINE_PITFALL_SYSTEM = """你是临床督导。请根据这一次历史会谈的总结与对话片段，提炼 0–2 条咨询师今后应注意避免的失误或改进点（避坑提醒）。

规则：
- 只依据实际发生的内容，不要编造。
- rule_id 从 A1(一次多问)/A2(诊断)/A4(越流派)/A8(附和反谄媚)/B1(理解不足)/B4(说教替代提问)/B5(跑题)/B6(过早建议或塞太多)/GEN 中选一个。
- 没有明显需要提醒的则返回空列表。

只输出 JSON：
{{"pitfalls": [{{"rule_id": "B6", "rule_label": "B6：过早给建议", "lesson": "一句话避坑提醒", "bad_example": "", "good_example": ""}}]}}"""


def bootstrap_user(user: str, max_sessions: int = 9):
    cfg = load_config()
    llm = LLM(cfg)
    store = UserStore(user, USERS_DIR)
    pitfalls = PitfallStore(store.dir)
    n_bf = pitfalls.backfill_from_trajectories(store.dir)
    print(f"从 trajectories.jsonl 回填避坑记录：{n_bf} 条", flush=True)

    done = store.state().get("sessions_done", 0)
    sessions = [store.session(i) for i in range(max(1, done - max_sessions + 1), done + 1)]
    sessions = [s for s in sessions if s and s.get("transcript")]
    if not sessions:
        print(f"未找到用户 {user} 的历史会谈。", flush=True)
        return

    model = (cfg.get("router_model") or "").strip() or cfg["critic_model"]
    skills_added = 0
    pitfalls_added = 0
    for sess in sessions:
        sn = sess.get("session_number", 0)
        added_s = extract_evolved_skills(llm, cfg, sess, store)
        skills_added += len(added_s)
        summ = sess.get("summary") or {}
        unresolved = (summ.get("client_state_analysis") or {}).get("unresolved_points_or_tensions", "")
        abstract = summ.get("session_summary_abstract", "")
        if abstract or unresolved:
            try:
                raw = llm.chat(
                    model,
                    [
                        {"role": "system", "content": MINE_PITFALL_SYSTEM},
                        {"role": "user", "content": f"【第 {sn} 次摘要】\n{abstract[:800]}\n\n【遗留张力】\n{unresolved[:400]}"},
                    ],
                    temperature=0.1,
                    json_mode=True,
                    thinking=False,
                    use_critic_client=True,
                )
                items = parse_json(raw).get("pitfalls") or []
                pitfalls_added += len(pitfalls.merge_entries(items[:2], int(sn)))
            except Exception as e:
                print(f"  第 {sn} 次避坑提炼跳过：{e}", flush=True)
        print(f"  第 {sn} 次完成（新增/更新技能 {len(added_s)} 条）", flush=True)

    print(f"完成：{user} → 技能树共 {len(SkillTreeStore(store.dir).load())} 条，避坑库共 {len(pitfalls.load())} 条（本次新增/更新技能 {skills_added}，避坑 {pitfalls_added}）。", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("user")
    ap.add_argument("--max-sessions", type=int, default=9)
    args = ap.parse_args()
    bootstrap_user(args.user, max_sessions=args.max_sessions)


if __name__ == "__main__":
    main()
