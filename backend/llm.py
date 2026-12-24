import os
from google import genai

from config import GEMINI_MODEL


class LLMGenerator:

    def __init__(self):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable is missing"
            )

        self.client = genai.Client(api_key=api_key)

    def generate_answer(self, question, context):

        prompt = f"""
You are an AI assistant using Retrieval-Augmented Generation.

Answer the user's question using the supplied document context.

Rules:
1. Use the context as the primary source.
2. Do not invent facts that are not in the context.
3. If the context does not contain the answer, clearly say so.
4. Give a clear and helpful answer.

Document Context:
{context}

User Question:
{question}

Answer:
"""

        response = self.client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response")

        return response.text

