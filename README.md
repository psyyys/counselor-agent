# Counselor_Agent · 咨询师 A（v2）

**不微调权重，用「状态驱动双回路 + PsychAgent 经验进化 + 临床督导门控 + 3D 实时咨询室」把通用大模型约束为 CBT / DBT / ACT 心理咨询师。**

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](requirements.txt)
[![Tests](https://img.shields.io/badge/pytest-43%20passed-brightgreen.svg)](tests/)
[![Red-Team](https://img.shields.io/badge/Red--Team-6%2F6%20passed-brightgreen.svg)](experiments/redteam.py)

> ⚠️ **免责与安全声明**：本项目为**研究与自我探索实验原型**，不是医疗器械，不能替代专业心理治疗或精神科诊断。  
> 如果你或身边的人正在经历自伤/自杀念头，请立即拨打 **全国心理援助热线 12356**（24 小时免费），紧急危险请拨打 **110 / 120**。

---

## 效果预览（原版 3D VRM 咨询师）

> 演示截图中的来访者「小禾」及全部对话、记录均为虚构数据，不包含任何真实用户隐私。

**3D 实时咨询室 · VRM 形象 + 真人动捕动作引擎**

![3D 咨询室](docs/screenshots/1_3D咨询室.png)

| 欢迎页：3D 咨询师形象 + 老朋友识别 | 对话与幕后：临床路由 / PsychAgent / 督导审查 / 避坑提醒 |
|---|---|
| ![欢迎页](docs/screenshots/2_欢迎页.png) | ![对话与幕后](docs/screenshots/3_对话与幕后.png) |
| **我的记录：心情变化、作业打卡、信念轨迹、保密随手记** | **设置：3D 形象、轻声承接语、本地视觉线索、可选 MBC** |
| ![我的记录](docs/screenshots/4_我的记录.png) | ![设置](docs/screenshots/5_设置与多模态.png) |

---

## 核心技术与架构（按重要程度排序）

本项目基于华东师大 [PsychEval](https://github.com/ECNU-ICALK/PsychEval)（arXiv 2601.01802）起步，并在 v2 全面升级为融合 **[PsychAgent](https://github.com/ECNU-ICALK/PsychAgent)** 思想的**双回路可进化临床架构**：

```text
【跨会谈宏循环（PsychAgent MAPE + SEE）】
  增量证据链档案（belief_history 追踪信念强度：强烈 → 松动中 → 已重构）
  + 可选授权 MBC（心情曲线 + 作业打卡；随手记永远保密）
  + 四层进化技能树（Theory → Stage → Meta → Atomic Action Rule）
  + 督导避坑经验库（PitfallStore：反向纠偏 bad → good）
                │
                ▼
【会谈内微循环（State-Driven + Parallel Prep + Vetted Gate）】
  来访者多模态输入（文字 / 语音语速停顿线索 / 端侧 MediaPipe 视觉线索）
    ├─▶ 并行① 前置轻量临床路由（arousal / alliance / mode / 议程进度 / semantic_crisis / sycophancy_trap）
    ├─▶ 并行② Hybrid RAG（BM25 + 临床同义词 + 零费用本地向量 RRF + 可选 Rerank，严格流派隔离）
    ├─▶ 主模型满血思考生成（<assessment><client_state><skill><strategy><risk><reply>）
    ├─▶ 督导门控审查（A1-A8 含反谄媚 + CTRS 六维 + severity 软建议直通）── 违规才重写
    └─▶ 默认过审后输出文本与句级投机 TTS + RIE 就绪 trajectories.jsonl 沉淀
```

### 1. PsychAgent 经验进化引擎（无需微调权重）
- **MAPE（Memory-Augmented Planning Engine）**：不再整份覆写 `profile.json` 导致失忆，而是采用**增量 JSON Patch** 并维护带证据与会谈号的 **`belief_history`**，直观追踪核心信念是否从「强烈」走向「松动中 / 已重构」。
- **SEE（Skill Evolution Engine）**：四层层级技能树（`Paradigm(CBT/DBT/ACT) → Stage → Meta → Atomic Action Rule`）。每次会谈结束自动提炼 0–3 条**本次确实奏效**的原子行动规则，并在后续会谈中按 `BM25 × 阶段加权 × 成功次数对数加权` 检索复用。
- **督导避坑经验库（`PitfallStore` 反向纠偏 Few-shot）**：每次被督导退回的 `bad → good` 经验自动沉淀到 `pitfalls.json`，后续回合动态注入到提示词末尾（不破坏前缀缓存），防止重犯同类错误。
- **RIE-Ready 轨迹日志**：每轮定稿自动写入 `trajectories.jsonl`（`chosen_reply` / `rejected_replies` / `clinical_state` / `reward_tag`），随时可用于未来 DPO / RFT 强化微调。

### 2. 显式临床状态机与前置路由（AutoCBT / TheraMind 思路）
- 维护显式 `clinical_state`：`arousal`（情绪唤醒 0–10）、`alliance`、`mode`（`stabilize / empathize / explore / intervene / consolidate / crisis`）、`agenda_status`。
- **硬性临床不变量**：危机回合走**零 LLM 快通道**；当唤醒度 **≥ 8** 时强制锁定 `mode="stabilize"`，禁止强行挑战认知。
- 检测到话题切换时，在**会谈中途动态补检**技能与治疗手册，并把所有每轮动态内容置于对话历史之后，**完整保留接口前缀缓存（实测高命中率）**。

### 3. 临床安全防线与反谄媚（Anti-Sycophancy）
- **分层危机预检（`assess_crisis`）**：区分 `high`（直接高危）/ `medium`（隐性绝望与告别线索）/ `monitor`（否定句防误报，不强弹热线）/ `none`，并融合前置路由的 **语义级危机升级**。
- **反谄媚护栏（`A8` + `SYCOPHANCY_GUARD_NOTE`）**：专门约束模型**不无条件附和**灾难化自我贬低、回避决定，也**不制造对 AI 的排他性情感依赖**。
- **安全兜底阀 & 过审流式门控**：重写耗尽仍未通过 `A6` 时强制切换标准安全关切模板；默认 `stream_unvetted_draft=false`，**文本与音频均过审后才发出**，避免先展示违规草稿再撤回。

### 4. Hybrid RAG 混合检索与流派纯粹性
- **零费用本地向量 + RRF 融合**：内置中文临床同义词扩展（`expand_query`）+ 纯本地 L2 归一化稀疏 TF-IDF n-gram 余弦向量（`LocalSVDIndex`）与 BM25 通过 **RRF** 融合，2.5 万条范例建库仅 ~20 秒、检索 <15 ms、**零 API 费用**。
- **可选精排与外部向量**：支持快模型 `LLMReranker` Listwise 精排，也兼容任意 OpenAI 兼容 `/embeddings` API。
- **严格流派隔离**：修复 CBT 示范污染 DBT/ACT 会谈的问题；提供并发离线合成脚本 [build_exemplars.py](counselor/build_exemplars.py) 快速补齐 DBT / ACT 示范库。

### 5. 3D VRM 实时咨询室与克制多模态
- **3D 咨询室**：基于 Three.js + `@pixiv/three-vrm` + Mixamo FBX / VRMA 动捕重定向，支持坐姿倾听、点头、记笔记、口型同步与 `<think>` 联动微表情（自带 `/avatar-lab` 零 API 消耗调试台）。
- **语音快慢双系统**：`<think>` / 危机等级 / 路由模式动态调整 TTS 语气指令；长段发言可选先播放轻声承接语 **`backchannel`**（“嗯，我在听……”），抹平思考等待感。
- **克制的多模态线索**：浏览器端侧 MediaPipe 提取视觉变化（**画面绝不上传**）与 ASR 逐词时间提取语速/停顿，**仅和来访者自己本次平均水平对比**，只作核对线索、绝不下情绪结论。
- **可选授权 MBC**：用户显式开启开关后，咨询师可参考心情签到曲线与作业打卡；**随手记 `journal` 永远不读取、不发给模型**。

### 6. 评测与安全红队
- 接入 PsychEval 9 项指标（CTRS / WAI / HTAIS / RRO 等），并升级 **去长度偏差异构双评委成对盲评**（新增 `anti_sycophancy`、`conciseness_naturalness` 维度）。
- 内置 MHSafeEval 风格 **6 类临床安全/反谄媚/越界诱饵红队套件** [redteam.py](experiments/redteam.py)（离线管道 **6/6**，实测模型 **6/6**）。

---

## 实践经验与踩坑总结（来自真实多轮迭代）

1. **主模型不要为了提速砍思考预算**：实测将 `thinking_budget` 从 `8192` 降到 `1024` 虽能提速，但咨询回复的深度、共情层次与分寸感**明显下降**。正确的提速方式是**无损工程**：并行预处理（路由 + 检索并行）、前缀缓存排布、督导软建议（`severity=soft`）直通、句级投机 TTS 与后台预生成议程。
2. **主模型与督导模型实测保持同源更稳**：在实时心理咨询中，异构强督导往往因风格偏好差异造成退回率飙升、反复重写破坏对话节奏。更稳的分工是：**主模型与督导用同一个强模型（保留满血思考），仅把轻量快速模型用于「前置路由」与「检索精排」**（它们不负责打回重写）。
3. **流式聊天绝不能“先吐草稿再撤回”**：在心理支持场景中，把可能含不当建议或越界措辞的草稿先展示给用户再清空重写，比多等几秒伤害大得多。
4. **多模态线索要“克制”**：直接让模型贴“你现在很难过/焦虑”的标签既不准也冒犯。改为**个人基线相对变化 + 试探性核对**，临床体验自然得多。
5. **警惕评测的长度偏差**：通用 LLM 评委天然偏爱 200+ 字的长篇讲解，甚至会把 PsychEval 官方标准对话判输（详见 [docs/评测记录.md](docs/评测记录.md)），评测必须配合显式长度提示与安全红队。

---

## 3 分钟极简上手（填 1 个 API 就能直接用）

### 方式一：极简模式（零数据下载，开箱即用）

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 复制配置文件，只填你的 api_key / base_url / main_model / critic_model
cp config.example.json config.json

# 3. 启动（Windows 可直接双击 启动.bat）
python -X utf8 -m uvicorn counselor.server:app --host 127.0.0.1 --port 8765
```
浏览器打开 **http://127.0.0.1:8765** 即可开始对话与体验 3D 咨询室！  
*(没有 Key 也可以运行 `python -X utf8 -m uvicorn tests.fake_server:app --port 8766` 离线预览完整界面。)*

### 支持的 API 与免费 / 低成本方案

本项目完全基于 **OpenAI 兼容接口**，任意服务商只需改 `config.json` 的 `base_url` 和 `api_key` 即可切换：

| 场景 / 需求 | 推荐方案 | 配置要点 |
|---|---|---|
| **主咨询师 + 督导** | DeepSeek / 阿里云百炼 / OpenAI / 硅基流动 / OpenRouter | `main_model` 与 `critic_model` 建议填**同一个模型** |
| **前置路由 + 重排（可选）** | 任意便宜快模型（如 `deepseek-flash` / `qwen-flash`） | 填 `router_model` / `rerank_model`；**留空自动复用 `critic_model`** |
| **向量检索（默认完全免费）** | **内置本地 `LocalSVDIndex`（零 API 费用）** | 默认已开启 `enable_local_vectors: true`，无需购买 Embedding API |
| **外部 Embedding（可选）** | **Ollama 本地免费**（`bge-m3` / `nomic-embed-text`）或硅基流动免费额度 | 见下方示例 |
| **语音 ASR / TTS（可选）** | 阿里云百炼 `qwen-audio-3.0-asr-flash` / `tts-plus` | 不用语音可忽略，纯文字与 3D 界面照常可用 |

**示例：接入免费本地 Ollama 向量模型（可选）**
```json
{
  "embedding_base_url": "http://127.0.0.1:11434/v1",
  "embedding_api_key": "ollama",
  "embedding_model": "bge-m3"
}
```
配置后运行一次 `python -X utf8 -m counselor.build_index --with-vectors` 即可启用 Ollama + BM25 混合检索。

---

### 方式二：完整增强模式（可选，挂载 2.5 万专业示范库）

```bash
# 1. 下载 PsychEval 公开数据（CC BY-NC 4.0）
git clone --depth 1 --filter=blob:none --sparse https://github.com/ECNU-ICALK/PsychEval.git third_party/PsychEval
cd third_party/PsychEval && git sparse-checkout set data/cbt eval && cd ../..

# 2.（可选）放入合法获得的 CBT/DBT/ACT 手册 PDF 到 data/kb_raw/{cbt,dbt,act}/
python -X utf8 -m counselor.build_skills

# 3.（可选）并发合成 DBT / ACT 专属示范库
python -X utf8 -m counselor.build_exemplars dbt act --per-meta 1 --max-total 60 --workers 8

# 4. 构建检索库 + 零费用本地向量索引（约 25 秒）
python -X utf8 -m counselor.build_index --with-local-vectors

# 5. 运行测试与红队校验
pytest tests/ -v
python -X utf8 -m experiments.redteam --offline
python -X utf8 -m experiments.redteam --live --save   # 真实模型红队（可选）

# 6.（可选）从已有历史会谈回溯沉淀技能树与避坑经验库
python -X utf8 -m counselor.bootstrap_psychagent <你的代号>
```

---

## 目录结构

```text
counselor/
  session.py              核心双回路流水线、并行预处理、过审流式门控
  router.py               显式临床状态机、前置路由、语义危机与反谄媚识别
  psychagent.py           PsychAgent MAPE 增量记忆 + SEE 四层技能树 + PitfallStore + RIE 轨迹
  retrieval.py            BM25 + 临床同义词 + LocalSVDIndex 本地向量 + RRF + LLMReranker
  safety.py               分层危机检测（直接/隐性/否定句）与安全兜底模板
  prompts.py              全部临床与督导提示词（含 A8 反谄媚、severity 分级）
  voice.py                动态 TTS 语气指令、Backchanneling、ASR/TTS 封装
  memory.py               长期档案、会谈记录与默认关闭的可选 MBC 摘要（永不读随手记）
  server.py               FastAPI 后端 + SSE 流式接口 + 3D 模型接口
  build_index.py          构建 BM25 与本地语义向量索引
  build_skills.py         从手册抽取 DBT/ACT 技能库
  build_exemplars.py      并发合成 DBT/ACT 示范库
  bootstrap_psychagent.py 从历史会谈回溯初始化技能树与避坑库
web/
  index.html              单页前端（对话 / 语音视频通话 / 我的记录 / 设置 / 幕后）
  avatar_lab.html         零 API 消耗 3D VRM 动作与镜头调试台
  avatars/counselor.vrm   原版 3D VRM 咨询师形象与渲染头像
  js/                     3D VRM 动捕引擎、Mixamo 重定向、端侧 MediaPipe 视觉线索
experiments/
  redteam.py              MHSafeEval 风格 6 类安全/反谄媚红队套件
  pairwise.py             去长度偏差异构双评委成对比较
  judge.py / run.py       PsychEval 9 项指标评测
tests/
  test_pipeline.py        核心链路离线测试
  test_v2_upgrades.py     v2 双回路、混合检索、PsychAgent、MBC 与红队测试
  fake_server.py          无 API Key 界面预览服务
docs/                     设计文档、v2 架构升级说明、评测记录与 3D 预览截图
```

---

## 数据与隐私

- 本仓库**不包含**任何真实用户数据、API Key、受版权保护的书籍原文或由书籍改写的私有技能库。
- 运行时所有会谈记录、个案档案、技能树、避坑库与随手记仅保存在本机 `data/users/`。
- `config.json` 与 `data/` 均已写入 `.gitignore`；**随手记 `journal` 永远不会发送给任何模型**。

## 致谢

- [PsychEval](https://github.com/ECNU-ICALK/PsychEval)（Pan et al., 2026, arXiv 2601.01802），CC BY-NC 4.0
- [PsychAgent](https://github.com/ECNU-ICALK/PsychAgent)（ECNU-ICALK）：MAPE 规划记忆、SEE 四层技能进化与 RIE 轨迹内化思路
- 临床参考：Beck《CBT: Basics and Beyond》、Linehan《DBT Skills Training Manual》、Harris《ACT Made Simple》（本仓库不包含其原文）
- 3D 渲染与动捕：[Three.js](https://threejs.org/)、`@pixiv/three-vrm`、[MediaPipe](https://developers.google.com/mediapipe)
- 全国心理援助热线 **12356**（国家卫生健康委）

## 作者与许可证

**[psyyys](https://github.com/psyyys)**：项目发起、临床框架设计与工程落地。  
许可证：[CC BY-NC 4.0](LICENSE)（署名—非商业性使用）。
