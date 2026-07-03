@echo off
chcp 65001 > nul

echo サーバーを起動しています...
start "WebSocket Server" uvicorn server:socket_app --host 0.0.0.0 --port 8765

echo サーバーの立ち上がりを待機しています...
timeout /t 3 /nobreak > nul

echo AIボットを起動しています...
start "AI Bot: Machine Learning2" python machine_learning\ai_bot2.py --url http://localhost:8765 --room room1 --name ai_bot_machine_learning2
start "AI Bot: Machine Learning" python machine_learning\ai_bot.py --url http://localhost:8765 --room room1 --name ai_bot_machine_learning

echo 観戦者を起動しています...
python clients\spectator_gui.py --url http://localhost:8765 --room room1

echo 観戦者GUIが閉じられたため、スクリプトを終了します。
echo ※起動したサーバーやボットのウィンドウは手動で閉じてください。
pause