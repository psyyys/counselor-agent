"""耗时日志：每次模型/接口调用打一行 TIMING 到控制台，并追加 data/timing.log（JSONL，便于事后统计）。"""
import json
from datetime import datetime

from .config import DATA

LOG_PATH = DATA / "timing.log"


def log_event(kind: str, **fields):
    rec = {"ts": datetime.now().isoformat(timespec="milliseconds"), "kind": kind, **fields}
    line = json.dumps(rec, ensure_ascii=False)
    print("TIMING " + line, flush=True)
    try:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass