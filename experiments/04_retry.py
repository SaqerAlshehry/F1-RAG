import time

import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()
client = OpenAI()
MODEL = "gpt-5.4-mini-2026-03-17"


class F1Answer(BaseModel):
    answer: str
    confidence: float
    sources: list[str]
    driver_name: str | None = Field(description="The driver the question is about, or null if none")


def ask(question: str, max_attempts: int = 3) -> F1Answer:
    for attempt in range(max_attempts):
        try:
            response = client.responses.parse(
                model=MODEL,
                instructions="You are a Formula 1 expert. Give a short answer, a confidence between 0 and 1, and the sources you rely on.",
                input=question,
                text_format=F1Answer,
            )
            result = response.output_parsed
            if result is None:
                raise ValueError("model refused or returned nothing")   
            return result                                               

        except (ValidationError, ValueError, openai.APIError) as e:
            print(f"attempt {attempt + 1}/{max_attempts} failed: {e}")
            if attempt < max_attempts - 1:
                time.sleep(2 ** attempt)                                

    raise RuntimeError(f"All {max_attempts} attempts failed")           


result = ask("Who won the 2021 F1 Championship?")
print("answer:     ", result.answer)
print("confidence: ", result.confidence)
print("sources:    ", result.sources)
print("driver_name:", result.driver_name)
