"""读取 config.json；所有路径集中在这里。"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
KB_RAW = DATA / "kb_raw"            # 手册原文（pdf）
INDEX_DIR = DATA / "index"          # 生成的检索索引
USERS_DIR = DATA / "users"          # 每个用户的长期记忆
PSYCHEVAL_CBT = ROOT / "third_party" / "PsychEval" / "data" / "cbt"
WEB_DIR = ROOT / "web"

DEFAULTS = {
    "api_key": "",
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "main_model": "qwen-plus",
    "critic_model": "qwen-flash",
    "main_temperature": 0.7,
    "critic_temperature": 0.0,
    "history_messages": 0,        # 0 = 当前会谈全量历史（无损）；正数 = 只取最近 N 条
    "exemplars_per_turn": 3,
    "skills_per_session": 12,
    "manual_chunks_per_session": 4,
    "max_revisions": 1,
    "enable_thinking": False,
    "thinking_budget": 8192,      # 保持满血思考强度以保证咨询质量；None = 不限制
    "reasoning_effort": None,     # qwen4-max-preview 用 low/medium/xhigh；与 thinking_budget 二选一
    "critic_base_url": "",        # 可选：异构督导模型接口地址；留空复用主客户端
    "critic_api_key": "",         # 可选：异构督导模型 API Key；留空复用 api_key
    "router_model": "",           # 预留：Phase 2 前置路由模型；留空回退 critic_model
    "critic_enable_thinking": False,   # 督导默认不思考；打开后可单独设 critic_thinking_budget
    "critic_thinking_budget": None,
    "end_enable_thinking": False,      # 会谈结束（总结/档案/计划）默认关闭思考，避免 1–3 分钟等待
    "end_thinking_budget": 1024,
    "pregen_enable_thinking": True,    # 后台预生成议程允许更高思考预算（不阻塞用户）
    "pregen_thinking_budget": 8192,
    "stream_unvetted_draft": False,    # 安全默认：督导过审前不向前端吐出未审草稿 delta
    # Phase 2：会谈内微循环（轻量前置路由 + 动态补检）
    "enable_router": True,
    "dynamic_skills_per_turn": 4,
    "dynamic_manuals_per_turn": 2,
    # Phase 3：Hybrid RAG（本地 SVD 语义向量 + BM25 + LLM Rerank；可选 API embedding_model）
    "enable_local_vectors": True,
    "embedding_model": "",
    "embedding_base_url": "",
    "embedding_api_key": "",
    "enable_rerank": True,
    "rerank_model": "",
    "rerank_top_k": 10,
    # Phase 4：语音快慢双系统承接语
    "enable_backchannel": True,
    "backchannel_min_chars": 25,
    # Phase 5：PsychAgent（SEE 技能进化 + 督导避坑经验库 + RIE 就绪轨迹日志）
    "enable_skill_evolution": True,
    "enable_pitfall_memory": True,
    "enable_trajectory_log": True,
    # 语音（打电话模式）
    "asr_model": "qwen-audio-3.0-asr-flash",
    "tts_model": "qwen-audio-3.0-tts-plus",
    "tts_voice": "longanlingxin",          # 默认音色
    # 设置里可选的音色（qwen-audio-3.0-tts-plus 的系统音色，官方音色表 2026-10-28）
    "tts_voices": {"longanlingxin": "龙安灵心 · 女声 · 知心温暖", "longanlufeng": "龙安鲁风 · 男声 · 明亮开朗"},
    "tts_instruction": "语速稍慢，语气温和、平静、亲切，像在安静的房间里和人谈心。",
    # 评测用评委。留空 = 用 main_model。换别的模型前先查价格（qwen3.8-max、glm-5.3 很贵，glm-5.3 还关不掉思考）
    "judge_model": "",
    "judge_model_2": "",
}


def load_config(path: Path | None = None) -> dict:
    cfg = dict(DEFAULTS)
    path = path or ROOT / "config.json"
    if path.exists():
        cfg.update(json.loads(path.read_text(encoding="utf-8")))
    if not cfg["api_key"] or cfg["api_key"].startswith("在这里填"):
        cfg["api_key"] = os.environ.get("DASHSCOPE_API_KEY", "")
    cfg["judge_model"] = cfg["judge_model"] or cfg["main_model"]
    cfg["judge_model_2"] = cfg["judge_model_2"] or cfg["judge_model"]
    return cfg
