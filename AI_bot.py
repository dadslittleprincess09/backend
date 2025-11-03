from flask import Flask, render_template, request, jsonify
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from flask_cors import CORS
from dotenv import load_dotenv
import os

# ✅ Load environment variables from .env
load_dotenv()

# ✅ Get Hugging Face token securely
token = os.getenv("HF_TOKEN")

if not token:
    raise ValueError("❌ HF_TOKEN not found. Please add it to your .env file in the project root.")

# ✅ Login to Hugging Face securely
login(token=token)

# ✅ Initialize Flask
app = Flask(__name__)
CORS(app)


# 🔄 Load Gemma model once
def load_model():
    print("🔄 Loading Gemma 2B... please wait...")
    model_name = "google/gemma-2b-it"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="cpu"
    )

    print("✅ Model loaded successfully!")
    return tokenizer, model


# ✅ Load model and tokenizer at startup
tokenizer, model = load_model()

# ✅ Store chat history in memory
chat_history = []


# 💬 Function to generate AI reply
def gemma_reply(user_msg, json_text):
    system_prompt = f"""
You are a financial advisor.
Do all mathematical calculations when the user asks.
You are tracking financial details given below.
Give short, direct answers (2–3 lines max).
Respond line by line.
Do NOT repeat or rewrite the question.
Create detailed explanations only when required.
If the user asks about daily expenses, budget, or saving money,
respond as a smart personal finance advisor.

=== USER MONTHLY FINANCE DATA (JSON) ===
{json_text}
=== END JSON ===
"""

    prompt = system_prompt + f"\nUser: {user_msg}\nAdvisor:"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    output = model.generate(
        **inputs,
        max_new_tokens=120,
        temperature=0.15,
        do_sample=False,
        top_p=1.0,
        repetition_penalty=1.2,
        pad_token_id=tokenizer.eos_token_id
    )

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)
    reply = decoded.split("Advisor:")[-1].strip()
    return reply


# ✅ API endpoint for chatbot
@app.route("/get_response", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        data = request.get_json()
        user_msg = data.get("user_input", "")
        json_text = data.get("json", {})
        bot_msg = gemma_reply(user_msg, json_text)

        chat_history.append(("You", user_msg))
        chat_history.append(("Gemma", bot_msg))

        return jsonify({"response": bot_msg})

    return jsonify({"response": "Welcome to the Smart Finance Advisor API!"})


# ✅ Run Flask app
if __name__ == "__main__":
    app.run(debug=True)
