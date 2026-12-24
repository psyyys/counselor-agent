@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist config.json (
    copy config.example.json config.json >nul
    echo 已为你创建 config.json，请先填入你的 API Key 后再启动。
    pause
    exit /b 1
)
if exist third_party\PsychEval\data\cbt (
    if not exist data\index\exemplars.pkl python -X utf8 -m counselor.build_index --with-local-vectors
)
start "" http://127.0.0.1:8765
python -X utf8 -m uvicorn counselor.server:app --host 127.0.0.1 --port 8765
pause
