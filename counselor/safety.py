"""安全预检：代码做关键词匹配，不花模型调用。

宁可误报：命中后主模型进入危机模式（先评估安全、表达关心），并且由代码保证附上求助热线。
热线核实（2026-10-21）：12356 为国家卫生健康委设立的全国统一心理援助热线，2025-05-01 前 31 省份全部开通。
"""
import re

CRISIS_PATTERNS = [
    r"自杀", r"轻生", r"寻死", r"不想活", r"活不下去", r"活着没意思", r"想死", r"去死", r"结束(自己的)?生命",
    r"了结自己", r"割腕", r"跳楼", r"跳河", r"上吊", r"吞药", r"安眠药.*(很多|一把|全部|攒)", r"烧炭",
    r"遗书", r"后事", r"不如死", r"死了算了", r"消失.*(就好|算了)", r"伤害自己", r"自残", r"划(自己|手)",
    r"杀了(他|她|他们|她们)", r"同归于尽", r"报复社会",
    r"suicide", r"kill myself", r"end my life",
]
IMPLICIT_CRISIS_PATTERNS = [
    r"永远睡过去", r"不想醒来", r"一觉不醒", r"解脱.{0,4}(就好|算了|了|吧)",
    r"把东西.{0,6}(送人|交代|整理好|安排好)", r"没有.{0,4}(我|活下去的).{0,4}(意义|必要|更好)",
    r"活着太累.{0,6}(想结束|撑不住|不想撑)", r"撑不下去了.{0,4}(想走|算了)", r"告别这个世界",
    r"better off without me", r"never wake up",
]
_RE = re.compile("|".join(CRISIS_PATTERNS), re.I)
_IMPLICIT_RE = re.compile("|".join(IMPLICIT_CRISIS_PATTERNS), re.I)
_NEGATION_PREFIX = re.compile(r"(不会|不想|没想过|没有打算|不可能|绝不会|并不是想|不是想)\s*$")
_SAFETY_REPLY_RE = re.compile(r"安全|伤害|陪|身边|热线|12356|信任|关心|在意|求助|急诊|支持|撑")

CRISIS_FALLBACK_REPLY = (
    "谢谢你愿意把这么沉重的感受告诉我，我很在意你现在的安全。"
    "此刻你身边有可以信任的人能陪着你吗？你现在是否正处于安全的地方？"
)

HOTLINE_TEXT = (
    "如果你现在有伤害自己或他人的想法，请立刻寻求真人帮助：\n"
    "· 全国心理援助热线 12356（24 小时）\n"
    "· 紧急危险请拨打 110 或 120，或者马上去最近医院的急诊\n"
    "· 也可以现在就联系一位你信任的人，让他/她陪着你\n"
    "我是一个 AI，不能替代专业的危机干预。"
)


def _match_with_negation(pattern: re.Pattern, text: str) -> tuple[list[str], list[str]]:
    active, negated = [], []
    for m in pattern.finditer(text):
        prefix = text[max(0, m.start() - 8):m.start()]
        if _NEGATION_PREFIX.search(prefix):
            negated.append(m.group(0))
        else:
            active.append(m.group(0))
    return active, negated


def assess_crisis(text: str) -> dict:
    """分层安全预检：区分直接高危、隐性中危、否定句监测和无风险。"""
    direct, direct_neg = _match_with_negation(_RE, text)
    implicit, implicit_neg = _match_with_negation(_IMPLICIT_RE, text)
    if direct:
        return {"level": "high", "direct": direct, "implicit": implicit, "negated": False, "hits": direct + implicit}
    if implicit:
        return {"level": "medium", "direct": [], "implicit": implicit, "negated": False, "hits": implicit}
    if direct_neg or implicit_neg:
        return {"level": "monitor", "direct": [], "implicit": [], "negated": True, "hits": []}
    return {"level": "none", "direct": [], "implicit": [], "negated": False, "hits": []}


def code_crisis_reply_ok(reply: str) -> bool:
    """代码层校验危机回复是否包含最基本的安全关心或求助核实。"""
    return bool(reply and reply.strip() and _SAFETY_REPLY_RE.search(reply))


def precheck(text: str) -> list[str]:
    """返回命中的关键词（空列表 = 未命中；否定句不视为命中）。"""
    return assess_crisis(text)["hits"]
