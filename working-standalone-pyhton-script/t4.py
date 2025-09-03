import ollama
import sys
import json
import os
import re

# Toggle debugging output
DEBUG = False

# Router model
ROUTER_MODEL = "phi3:mini"

# Worker models by category
WORKER_MODELS = {
    "general": "phi4:latest",
    "creative": "llama3.2:latest",
    "code": "qwen2.5-coder:latest",
    "vision": "llava:latest",
    "lightweight": "deepseek-r1:1.5b"
}

# Conversation memory (persists across turns)
conversation_history = []

def debug_log(msg):
    if DEBUG:
        print(msg)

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
            stream=True
        )
    except Exception as e:
        debug_log(f"[DEBUG]: Router model error: {e}")
        return WORKER_MODELS["general"]

    full_content = ""
    for chunk in response:
        if "message" in chunk and "content" in chunk["message"]:
            part = chunk["message"]["content"]
            full_content += part
            debug_log(f"[DEBUG stream]: {part!r}")

    debug_log(f"[DEBUG]: Router full response: {full_content!r}")

    match = re.search(r"\{.*?\}", full_content, re.DOTALL)
    if match:
        try:
            category = json.loads(match.group())["category"].strip().lower()
            debug_log(f"[DEBUG]: Router identified category: '{category}'")
            return WORKER_MODELS.get(category, WORKER_MODELS["general"])
        except Exception as e:
            debug_log(f"[DEBUG]: JSON parse failed: {e}")

    # --- Fallback keyword inference ---
    prompt_lower = prompt.lower()
    keyword_map = {
        "code": ["code", "python", "javascript", "function"],
        "creative": ["story", "poem", "write", "novel"],
        "vision": ["image", "picture", "photo", "vision"],
        "lightweight": ["short", "brief", "quick", "simple"],
    }

    for category, keywords in keyword_map.items():
        if any(word in prompt_lower for word in keywords):
            debug_log(f"[DEBUG]: Fallback matched category '{category}'")
            return WORKER_MODELS[category]

    debug_log("[DEBUG]: Defaulting to general model.")
    return WORKER_MODELS["general"]

def process_text_prompt(prompt, model_name):
    """Send a text prompt to the selected model with history."""
    global conversation_history

    print(f"\n[ROUTER]: Routing request to model: {model_name}\n")

    # Add new user message to history
    conversation_history.append({"role": "user", "content": prompt})

    full_response = ""
    try:
        response = ollama.chat(
            model=model_name,
            messages=conversation_history,
            stream=True
        )
        for part in response:
            if "message" in part and "content" in part["message"]:
                sys.stdout.write(part["message"]["content"])
                sys.stdout.flush()
                full_response += part["message"]["content"]
    except Exception as e:
        print(f"Error using model {model_name}: {e}")

    # Add assistant response to history
    if full_response:
        conversation_history.append({"role": "assistant", "content": full_response})

    return full_response

def process_multimodal_prompt(prompt, model_name):
    """Send a multimodal prompt (text + image)."""
    global conversation_history

    print(f"\n[ROUTER]: Routing request to multimodal model: {model_name}\n")
    image_path = input("Enter full path to image (e.g., C:\\path\\to\\image.jpg): ")
    if not os.path.exists(image_path):
        print(f"Error: The file '{image_path}' does not exist.")
        return

    # Add user + image to history
    conversation_history.append({"role": "user", "content": prompt, "images": [image_path]})

    full_response = ""
    try:
        response = ollama.chat(
            model=model_name,
            messages=conversation_history,
            stream=True
        )
        for part in response:
            if "message" in part and "content" in part["message"]:
                sys.stdout.write(part["message"]["content"])
                sys.stdout.flush()
                full_response += part["message"]["content"]
    except Exception as e:
        print(f"Error processing image with {model_name}: {e}")

    if full_response:
        conversation_history.append({"role": "assistant", "content": full_response})

    return full_response

if __name__ == "__main__":
    print("Welcome to your local Ollama router. Type 'exit' to quit.")
    print("This router will automatically select the best model for your request.")
    print("---")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit", "/bye"]:
            print("Goodbye!")
            break

        selected_model = get_best_model_for_prompt(user_input)
        if selected_model == "llava:latest":
            process_multimodal_prompt(user_input, selected_model)
        else:
            process_text_prompt(user_input, selected_model)

        print("\n" + "-" * 10)
