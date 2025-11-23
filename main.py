import json
import time
from datetime import datetime
import requests
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

LOG_FILE = Path("log_history.json")
OLLAMA_API_URL = "http://localhost:11434/api/generate"

def load_logs():
    if not LOG_FILE.exists():
        return []
    with open(LOG_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_log_entry(entry):
    logs = load_logs()
    logs.append(entry)
    with open(LOG_FILE, 'w', encoding='utf-8') as f:
        json.dump(logs, f, ensure_ascii=False, indent=4)

@app.post("/stream_chat")
async def stream_chat(request: Request):
    data = await request.json()
    prompt = data.get("prompt", "")

    if not prompt:
        return {"error": "Prompt is required"}

    start_time = time.time()
    log_entry = {
        "id": str(int(time.time() * 1000)),
        "prompt": prompt,
        "start_time": datetime.now().isoformat(),
        "full_response": "",
        "char_count": 0,
        "duration_sec": 0,
        "status": "in_progress"
    }

    def generate_response():
        full_response_text = ""
        char_count = 0

        payload = {
            "model": "gemma:2b",
            "prompt": prompt,
            "stream": True
        }

        try:
            with requests.post(OLLAMA_API_URL, json=payload, stream=True) as r:
                r.raise_for_status()

                for chunk in r.iter_lines():
                    if chunk:
                        decoded_chunk = chunk.decode('utf-8')
                        try:
                            data = json.loads(decoded_chunk)
                            content = data.get("response", "")

                            if content:
                                yield content
                                full_response_text += content
                                char_count += len(content)

                            if data.get("done"):
                                break
                        except json.JSONDecodeError:
                            continue

        except requests.exceptions.RequestException as e:
            error_msg = f"Ошибка Ollama: {e}"
            yield f"[ERROR] {error_msg}"
            log_entry["full_response"] = error_msg
            log_entry["status"] = "error"
            log_entry["duration_sec"] = time.time() - start_time
            save_log_entry(log_entry)
            return

        log_entry["full_response"] = full_response_text
        log_entry["char_count"] = char_count
        log_entry["duration_sec"] = time.time() - start_time
        log_entry["status"] = "completed"
        save_log_entry(log_entry)

    return StreamingResponse(generate_response(), media_type="text/plain")


@app.get("/metrics", response_class=HTMLResponse)
async def get_metrics():
    logs = load_logs()

    total_requests = len(logs)
    completed_requests = sum(1 for log in logs if log['status'] == 'completed')
    total_chars = sum(log['char_count'] for log in logs)

    html_content = f"""
    <html>
    <head><title>LLM Метрики</title></head>
    <body>
        <h1>? LLM Метрики и Логи</h1>
        <h2>Статистика Затрат:</h2>
        <ul>
            <li>Общее количество запросов: <strong>{total_requests}</strong></li>
            <li>Успешно завершенных запросов: <strong>{completed_requests}</strong></li>
            <li>Суммарный объем (символов) ответов: <strong>{total_chars}</strong></li>
        </ul>

        <h2>Последние Запросы:</h2>
        <table border="1" style="width:100%; text-align:left;">
            <tr>
                <th>Время</th>
                <th>Запрос</th>
                <th>Ответ (кратко)</th>
                <th>Длительность (с)</th>
            </tr>
            {"".join(f'''
            <tr>
                <td>{log["start_time"].split("T")[1].split(".")[0]}</td>
                <td>{log["prompt"][:50]}...</td>
                <td>{log["full_response"][:50]}...</td>
                <td>{log["duration_sec"]:.2f}</td>
            </tr>
            ''' for log in logs[-5:][::-1])}
        </table>

        <p>Полные логи доступны в файле <code>{LOG_FILE}</code></p>
    </body>
    </html>
    """
    return html_content