from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import os, re, aiohttp
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")

app = FastAPI()
templates = Jinja2Templates(directory="templates")

async def call_openrouter_messages(messages, model="google/gemini-flash-1.5"):
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "react-agent-demo"
    }
    payload = {
        "model": model,
        "messages": messages,
    }

    async with aiohttp.ClientSession() as session:
        async with session.post("https://openrouter.ai/api/v1/chat/completions", json=payload, headers=headers) as resp:
            data = await resp.json()
            return data["choices"][0]["message"]["content"]

# Hàm tìm kiếm Google qua SerpAPI
async def search_google(query: str):
    async with aiohttp.ClientSession() as session:
        async with session.get("https://serpapi.com/search.json", params={"q": query, "api_key": SERPAPI_API_KEY}) as resp:
            data = await resp.json()
            results = data.get("organic_results", [])
            return "\n".join([r["title"] + ": " + r.get("snippet", "") for r in results[:3]])

# Hàm ReAct Agent
async def run_react_agent(question: str, history_messages):
    log = f"Câu hỏi: {question}\n"
    system_msg = {
        "role": "system",
        "content": "Bạn là một trợ lý thông minh, trả lời tiếng Việt rõ ràng, dễ hiểu."
    }

    history = [system_msg] + history_messages + [{
        "role": "user",
        "content": f"""Bạn là một tác nhân trí tuệ sử dụng Thought, Action, và Observation để trả lời câu hỏi.
Hãy trả lời từng bước một.
Câu hỏi: {question}"""
    }]

    step = 1
    while step < 5:
        response = await call_openrouter_messages(history)
        log += f"\nThought {step}: {response}\n"
        history.append({"role": "assistant", "content": response})

        if "Final Answer:" in response or "Kết luận cuối:" in response:
            break

        match = re.search(r"Act\[Search\[(.*?)\]\]", response)
        if match:
            query = match.group(1)
            obs = await search_google(query)
            obs_text = f"Observation: {obs}"
            log += f"\n{obs_text}\n"
            history.append({"role": "user", "content": obs_text})
        else:
            break

        step += 1

    return log

# Format lại phần CoT nếu chưa rõ ràng
def format_cot_response(raw: str) -> str:
    # Nếu đã có từ "Bước" thì thôi
    if "Bước" in raw:
        return raw
    lines = re.split(r'[\n\.]', raw)
    steps = [line.strip() for line in lines if line.strip()]
    result = ""
    for i, step in enumerate(steps, 1):
        result += f"Bước {i}: {step}\n"
    return result.strip()

# Giao diện chính
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# Model request từ frontend
class ChatRequest(BaseModel):
    question: str
    history: list  # [{role, content}]

# API chính xử lý câu hỏi
@app.post("/api/chat")
async def api_chat(req: ChatRequest):
    question = req.question
    history = req.history

    system_msg = {
        "role": "system",
        "content": "Bạn là một trợ lý thông minh, trả lời tiếng Việt rõ ràng, dễ hiểu."
    }

    # --- Chuẩn bị messages ---
    std_messages = [system_msg] + history + [{"role": "user", "content": question}]
    cot_messages = [system_msg] + history + [{
        "role": "user",
        "content": f"""Hãy suy nghĩ từng bước theo dạng:

Bước 1: ...
Bước 2: ...
...
Cuối cùng: ...

Câu hỏi: {question}"""
    }]

    # --- Gọi OpenRouter ---
    standard = await call_openrouter_messages(std_messages)
    cot_raw = await call_openrouter_messages(cot_messages)
    cot = format_cot_response(cot_raw)
    react = await run_react_agent(question, history)

    return JSONResponse(content={
        "standard": standard,
        "cot": cot,
        "react": react
    })
