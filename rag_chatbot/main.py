import os
from rag_core import RAGChatbot

api_key = os.getenv("GEMINI_API_KEY")
if not api_key and os.path.exists(".env"):
    for line in open(".env"):
        if line.startswith("GEMINI_API_KEY="):
            api_key = line.split("=", 1)[1].strip()
if not api_key:
    raise SystemExit("Set GEMINI_API_KEY (environment variable or .env file).")

bot = RAGChatbot(api_key, "documents")

print("🤖 Welcome to RAG AI Chatbot")
print("Type 'exit' to stop chatting")
print("------------------------------------")
while True:
    user_input = input("\nYou: ").strip()
    if user_input.lower() == "exit":
        print("AI: Thank you for chatting!")
        break
    if user_input:
        print("AI:", bot.ask(user_input))
