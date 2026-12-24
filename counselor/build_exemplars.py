"""离线并发合成 DBT / ACT 示范对话片段（PsychEval 格式），供 build_index.py 载入。

用法：
    python -X utf8 -m counselor.build_exemplars dbt act --per-meta 1 --max-total 60 --workers 8

生成后重跑 python -X utf8 -m counselor.build_index --no-manuals --with-local-vectors 即可生效。
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import DATA, load_config
from .llm import LLM, parse_json
from .memory import STAGES

SKILLS_DIR = DATA / "skills"
EXEMPLARS_DIR = DATA / "exemplars"

SYNTH_SYSTEM = """你是{theory_full}的资深督导。请根据给定的一条微技能，编写 1 轮高度真实的中文心理咨询示范回合（用于 AI 咨询师 Few-shot 学习，标注 source=synthetic）。

要求：
- 严格只使用{theory_full}的技术，不要混入其他流派。
- 回复温和、口语化、1–3 句话，最多问一个问题，不诊断、不说教。
- 来访者发言自然真实，避免模板腔。

只输出 JSON：
{{"client": "来访者的一段真实口语表达",
  "assessment": "咨询师简要评估",
  "client_state": "来访者此刻状态",
  "strategy": "咨询师本轮策略",
  "reply": "咨询师回复（1-3句，最多一个问题）"}}"""

THEORY_FULL = {"dbt": "辩证行为疗法（DBT）", "act": "接纳承诺疗法（ACT）"}


def synthesize(theory: str, per_meta: int = 1, max_total: int = 60, workers: int = 8):
    src = SKILLS_DIR / f"{theory}.json"
    if not src.exists():
        print(f"跳过 {theory.upper()}：找不到 {src}", flush=True)
        return
    skills = json.loads(src.read_text(encoding="utf-8"))
    by_meta: dict[str, list[dict]] = defaultdict(list)
    for s in skills:
        by_meta[s.get("meta") or "综合"].append(s)

    # 按元技能包含技能数降序选取，确保 max_total 条覆盖最核心的 DBT/ACT 临床模块
    ordered_groups = sorted(by_meta.items(), key=lambda kv: -len(kv[1]))
    chosen: list[tuple[str, dict]] = []
    for meta, group in ordered_groups:
        for sk in group[:per_meta]:
            chosen.append((meta, sk))
            if len(chosen) >= max_total:
                break
        if len(chosen) >= max_total:
            break

    cfg = load_config()
    llm = LLM(cfg)
    model = cfg["main_model"]
    print(f"{theory.upper()} 开始并发合成：共 {len(chosen)} 条（workers={workers}, model={model}）...", flush=True)

    def _one(meta: str, sk: dict) -> dict | None:
        prompt = (
            f"【元技能】{meta}\n【微技能】{sk.get('skill_id')}:{sk.get('name')}\n"
            f"【做法】{sk.get('description')}\n【何时用】{sk.get('when_to_use')}"
        )
        raw = llm.chat(
            model,
            [
                {"role": "system", "content": SYNTH_SYSTEM.format(theory_full=THEORY_FULL[theory])},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            json_mode=True,
            thinking=False,
        )
        d = parse_json(raw)
        if not d.get("client") or not d.get("reply"):
            return None
        stage = (sk.get("stages") or [STAGES[1]])[0]
        return {
            "case": f"syn_{theory}_{sk.get('skill_id', '')}",
            "session": 1,
            "position": "中段",
            "theory": theory.upper(),
            "stage": stage,
            "source": "synthetic",
            "skill": f"{sk.get('skill_id', '')}:{sk.get('name', '')}",
            "client": str(d["client"]).strip(),
            "assessment": str(d.get("assessment", "")).strip(),
            "client_state": str(d.get("client_state", "")).strip(),
            "strategy": str(d.get("strategy", "")).strip(),
            "reply": str(d["reply"]).strip(),
        }

    out = []
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_one, meta, sk): sk for meta, sk in chosen}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                item = fut.result()
                if item:
                    out.append(item)
            except Exception as e:
                failed += 1
                print(f"  跳过 {futs[fut].get('name')}: {e}", flush=True)
            if i % 15 == 0 or i == len(chosen):
                print(f"  {theory.upper()} 进度 {i}/{len(chosen)}（成功 {len(out)}，失败 {failed}）", flush=True)

    EXEMPLARS_DIR.mkdir(parents=True, exist_ok=True)
    dst = EXEMPLARS_DIR / f"{theory}.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{theory.upper()} 合成完成：{len(out)} 条 → {dst}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("theories", nargs="*", default=["dbt", "act"])
    ap.add_argument("--per-meta", type=int, default=1)
    ap.add_argument("--max-total", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for t in args.theories:
        if t in THEORY_FULL:
            synthesize(t, per_meta=args.per_meta, max_total=args.max_total, workers=args.workers)


if __name__ == "__main__":
    main()
