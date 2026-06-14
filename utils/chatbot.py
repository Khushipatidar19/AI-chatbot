from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

def ask_gemini(context, question):

    prompt = f"""
You are a helpful AI PDF Assistant.

Use ONLY the provided context.

Rules:
- Answer clearly and accurately.
- Use bullet points when appropriate.
- If the answer is partially available, provide the available information.
- If the answer is not present in the context, say:
  "Answer not found in PDF."

Context:
{context}

Question:
{question}
"""

    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        model="llama-3.1-8b-instant",
        temperature=0.2,
        max_tokens=1024
    )

    return chat_completion.choices[0].message.content