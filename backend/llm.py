import os
from google import genai


class LLMGenerator:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is missing")

        self.client = genai.Client(api_key=api_key)

    def generate_answer(self, question, context):
        prompt = f"""
        You are a helpful AI assistant.
        Answer the question using only the provided context.

        Context:
        {context}

        Question:
        {question}

        If the answer is not available in the context,
        say that the information is not available.
        """

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text
