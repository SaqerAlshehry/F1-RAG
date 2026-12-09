"""Query rewriting: expand known terms before retrieval.

Users may ask with words the regulations don't use (e.g. "DRS", which the
2026 rules replaced with Driver Adjustable Bodywork). A glossary match adds
the official term after the user's word, so the original words are kept.
"""

import re

REWRITER_VERSION = "glossary-v1"

# User term -> official term used in the regulations. Add only terms verified in the PDFs.
GLOSSARY = {
    "DRS": "Driver Adjustable Bodywork",
}


def rewrite(question):
    """Return the question with official terms added after glossary matches.

    "What is DRS?" -> "What is DRS (Driver Adjustable Bodywork)?"
    Questions without a match are returned unchanged.
    """
    for term, official in GLOSSARY.items():
        pattern = rf"\b{re.escape(term)}\b"
        # \g<0> is the matched text, so the user's own spelling is kept.
        question = re.sub(pattern, rf"\g<0> ({official})", question, flags=re.IGNORECASE)
    return question
