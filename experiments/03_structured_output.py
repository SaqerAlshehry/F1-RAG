
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field


load_dotenv()
client = OpenAI()
MODEL = "gpt-5.4-mini-2026-03-17"

class F1Answer(BaseModel):
    answer: str
    confidence: float
    sources: list[str]
    driver_name: str | None = Field(description="The driver the question is about, or null if none")

response = client.responses.parse(
    model = MODEL,
    instructions="You are a Formula 1 expert. Give a short answer, a confidence between 0 and 1, and the sources you rely on.",
    input = "who won 2021 F1 championship?",
    text_format = F1Answer
)

result = response.output_parsed
print(type(result))
print("answer: ", result.answer)
print("confidence:", result.confidence)
print("sources:   ", result.sources)
print("driver name: ", result.driver_name)