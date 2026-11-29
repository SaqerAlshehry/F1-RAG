

from pydantic import BaseModel, ValidationError

class F1Answer(BaseModel):
    answer : str
    confidence : float
    sources : list[str]

good = '{"answer": "DRS was removed in 2026.", "confidence": "0.9", "sources": ["2026 Sporting Regs"]}'
a = F1Answer.model_validate_json(good)
print(a.answer, a.confidence, type(a.confidence))   # "0.9" became 0.9 (float)

# 2. Bad JSON → clear error
bad = '{"answer": "DRS...", "confidence": "very sure"}'
try:
    F1Answer.model_validate_json(bad)
except ValidationError as e:
    print(e)