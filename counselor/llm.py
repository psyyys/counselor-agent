"""模型调用。千问走 OpenAI 兼容接口；换模型只改 config.json。"""
import json
import re
import threading
import time

from .timing import log_event


class LLM:
    def __init__(self, cfg: dict):
        from openai import OpenAI
        if not cfg["api_key"]:
            raise RuntimeError("没有找到 API Key：请在 config.json 里填 api_key，或设置环境变量 DASHSCOPE_API_KEY")
        # timeout 放宽到 300s：长逐字稿的总结/档案调用在 8192 思考下可能超过 180s。
        # max_retries=0：SDK 内部重试不留日志、还会和下面的重试循环叠加；重试统一由我们控制并记 TIMING。
        self.client = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"], timeout=300, max_retries=0)
        # 可选异构督导客户端：配置了 critic_base_url 或 critic_api_key 时独立初始化，避免同源盲区
        critic_base = (cfg.get("critic_base_url") or "").strip()
        critic_key = (cfg.get("critic_api_key") or "").strip()
        if critic_base or critic_key:
            self.critic_client = OpenAI(
                api_key=critic_key or cfg["api_key"],
                base_url=critic_base or cfg["base_url"],
                timeout=120,
                max_retries=0,
            )
        else:
            self.critic_client = self.client
        # 千问系模型默认会先"思考"：慢、输出 token 多。主模型按 config 决定；督导调用显式关掉思考。
        self.enable_thinking = bool(cfg.get("enable_thinking", False))
        self.thinking_budget = cfg.get("thinking_budget")
        self.reasoning_effort = cfg.get("reasoning_effort")
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._lock = threading.Lock()      # 抽技能、跑评测时多线程共用一个客户端

    def _kwargs(self, model: str, messages: list[dict], temperature: float, json_mode: bool,
                thinking: bool | None, thinking_budget: int | None) -> dict:
        kwargs = {"model": model, "messages": messages, "temperature": temperature}
        # enable_thinking 是千问系参数，非千问模型不发。thinking=None 用配置默认；False/True 覆盖（督导关思考）。
        if model.lower().startswith("qwen"):
            use_thinking = self.enable_thinking if thinking is None else bool(thinking)
            extra = {"enable_thinking": use_thinking}
            if use_thinking:
                # 限制思考长度来提速；reasoning_effort 与 thinking_budget 不能同时设
                budget = self.thinking_budget if thinking_budget is None else thinking_budget
                if self.reasoning_effort:
                    extra["reasoning_effort"] = self.reasoning_effort
                elif budget:
                    extra["thinking_budget"] = int(budget)
            kwargs["extra_body"] = extra
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def chat(self, model: str, messages: list[dict], temperature: float = 0.7, json_mode: bool = False,
             thinking: bool | None = None, thinking_budget: int | None = None,
             use_critic_client: bool = False) -> str:
        kwargs = self._kwargs(model, messages, temperature, json_mode, thinking, thinking_budget)
        client = self.critic_client if use_critic_client else self.client
        for attempt in range(3):
            try:
                t0 = time.perf_counter()
                resp = client.chat.completions.create(**kwargs)
                log_event("llm", model=model, ms=round((time.perf_counter() - t0) * 1000), attempt=attempt + 1)
                break
            except Exception as e:
                eb = kwargs.get("extra_body") or {}
                # 个别模型/套餐不认 thinking_budget / reasoning_effort：去掉后重试，保留 enable_thinking
                if attempt < 2 and ("thinking_budget" in eb or "reasoning_effort" in eb) and any(
                        k in str(e) for k in ("invalid_parameter", "thinking_budget", "reasoning_effort")):
                    eb.pop("thinking_budget", None)
                    eb.pop("reasoning_effort", None)
                    continue
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        with self._lock:
            self._count(resp)
        return resp.choices[0].message.content or ""

    def chat_stream(self, model: str, messages: list[dict], temperature: float = 0.7, json_mode: bool = False,
                    thinking: bool | None = None, thinking_budget: int | None = None):
        """流式输出，逐段 yield 正文（思考过程的 reasoning_content 不发出）。
        重试只在还没吐出任何正文前进行；吐到一半出错就抛出，由上层决定回退。"""
        kwargs = self._kwargs(model, messages, temperature, json_mode, thinking, thinking_budget)
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}
        t0 = time.perf_counter()
        first_ms, usage, attempt = None, None, 0
        for attempt in range(3):
            try:
                for chunk in self.client.chat.completions.create(**kwargs):
                    if getattr(chunk, "usage", None):
                        usage = chunk.usage
                    if not chunk.choices:
                        continue
                    text = getattr(chunk.choices[0].delta, "content", None)
                    if text:
                        if first_ms is None:
                            first_ms = round((time.perf_counter() - t0) * 1000)
                        yield text
                break
            except Exception as e:
                eb = kwargs.get("extra_body") or {}
                if attempt < 2 and first_ms is None and ("thinking_budget" in eb or "reasoning_effort" in eb) and any(
                        k in str(e) for k in ("invalid_parameter", "thinking_budget", "reasoning_effort")):
                    eb.pop("thinking_budget", None)
                    eb.pop("reasoning_effort", None)
                    continue
                if attempt == 2 or first_ms is not None:
                    raise
                time.sleep(2 * (attempt + 1))
        log_event("llm", model=model, ms=round((time.perf_counter() - t0) * 1000), attempt=attempt + 1,
                  stream=True, first_content_ms=first_ms)
        with self._lock:
            self.usage["calls"] += 1
            if usage:
                self.usage["prompt_tokens"] += usage.prompt_tokens
                self.usage["completion_tokens"] += usage.completion_tokens

    def _count(self, resp):
        self.usage["calls"] += 1
        if resp.usage:
            self.usage["prompt_tokens"] += resp.usage.prompt_tokens
            self.usage["completion_tokens"] += resp.usage.completion_tokens


class FakeLLM:
    """测试用：handler(model, messages, json_mode) -> str。"""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def chat(self, model, messages, temperature=0.7, json_mode=False, thinking=None, thinking_budget=None,
             use_critic_client=False):
        self.calls.append({"model": model, "messages": messages, "json_mode": json_mode,
                           "thinking": thinking, "thinking_budget": thinking_budget,
                           "use_critic_client": use_critic_client})
        self.usage["calls"] += 1
        return self.handler(model, messages, json_mode)

    def chat_stream(self, model, messages, temperature=0.7, json_mode=False, thinking=None, thinking_budget=None):
        self.calls.append({"model": model, "messages": messages, "json_mode": json_mode,
                           "thinking": thinking, "thinking_budget": thinking_budget, "stream": True})
        self.usage["calls"] += 1
        text = self.handler(model, messages, json_mode)
        for i in range(0, len(text), 7):      # 切成小段，模拟流式到达
            yield text[i:i + 7]


def parse_json(text: str) -> dict:
    """模型偶尔会包一层 ```json，这里剥掉再解析。"""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"模型输出里没有 JSON：{text[:200]}")
    return json.loads(text[start:end + 1])
