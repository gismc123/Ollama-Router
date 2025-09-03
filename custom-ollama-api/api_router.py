import ollama
import json
import re
from typing import List, Dict, Union
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
import asyncio

# The original routing logic from t4.py
ROUTER_MODEL = "phi3:mini"
WORKER_MODELS = {
    "general": "phi4:latest",
    "creative": "llama3.2:latest",
    "code": "qwen2.5-coder:latest",
    "vision": "llava:latest",
    "lightweight": "deepseek-r1:1.5b"
}

def get_best_model_for_prompt(prompt):
    """Route a prompt to the best model using router model classification + fallback."""

    router_system_prompt = (
        "You are an expert AI assistant that categorizes user prompts. "
        "Analyze the user's request and categorize it into one of the following: `general`, `lightweight`, `creative`, `code`, or `vision`. "
        "Respond ONLY with a JSON object: {\"category\": \"chosen_category\"}."
    )

    try:
        response = ollama.chat(
            model=ROUTER_MODEL,
            messages=[
                {"role": "system", "content": router_system_prompt},
                {"role": "user", "content": prompt}
            ],
            stream=False # Changed to False for API parsing
        )
        full_content = response['message']['content']
        
        match = re.search(r"\{.*?\}", full_content, re.DOTALL)
        if match:
            category = json.loads(match.group())["category"].strip().lower()
            return WORKER_MODELS.get(category, WORKER_MODELS["general"])
    except Exception as e:
        print(f"[ERROR]: Router model error: {e}")

    # Fallback keyword inference
    prompt_lower = prompt.lower()
    keyword_map = {
        "code": ["code", "python", "javascript", "function"],
        "creative": ["story", "poem", "write", "novel"],
        "vision": ["image", "picture", "photo", "vision"],
        "lightweight": ["short", "brief", "quick", "simple"],
    }
    for category, keywords in keyword_map.items():
        if any(word in prompt_lower for word in keywords):
            return WORKER_MODELS[category]

    return WORKER_MODELS["general"]

app = FastAPI()

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """OpenAI-compatible chat completion endpoint."""
    body = await request.json()
    messages = body.get("messages", [])
    stream = body.get("stream", False)
    
    # Get the latest user prompt
    user_prompt = messages[-1]["content"] if messages else ""

    if not user_prompt:
        return {"error": "No user message provided."}

    selected_model = get_best_model_for_prompt(user_prompt)
    print(f"\n[ROUTER]: Routing request to model: {selected_model}\n")

    # Filter out the "vision" model as it requires an image path which is not supported in this API setup
    if selected_model == "llava:latest":
        selected_model = WORKER_MODELS["general"]
        print("[WARNING]: Vision model selected, but multimodal input is not supported. Defaulting to general model.")

    async def generate_response():
        try:
            # Pass all messages to the selected model for conversation memory
            response_stream = ollama.chat(
                model=selected_model,
                messages=messages,
                stream=True
            )
            for part in response_stream:
                if "message" in part and "content" in part["message"]:
                    yield json.dumps(part) + "\n"
        except Exception as e:
            print(f"Error using model {selected_model}: {e}")
            yield json.dumps({"error": str(e)}) + "\n"

    if stream:
        return StreamingResponse(generate_response(), media_type="text/event-stream")
    else:
        # For non-streaming requests
        full_response = ""
        async for chunk in generate_response():
            try:
                data = json.loads(chunk)
                full_response += data.get("message", {}).get("content", "")
            except json.JSONDecodeError:
                pass
        return {
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": full_response
                },
                "finish_reason": "stop"
            }]
        }
