from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()
client = OpenAI()


MODEL = "gpt-5.4-mini-2026-03-17"

response = client.responses.create(
    model = MODEL,
    instructions="You are a concise Formula 1 expert. Answer in 2 sentences max.",
    input = "What is DRS in Formula 1?"
)


print(response.output_text)
print("---")
print(response.usage.input_tokens)
print(response.usage.output_tokens)