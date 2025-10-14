from __future__ import annotations
from typing import List

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from models.schemas import RatingResult


def build_rating_chain(llm: ChatOpenAI):
    template = (
        "You are an IELTS Writing Task 2 examiner. Evaluate each criterion INDEPENDENTLY using official band descriptors.\n"
        "Follow PDO: Purpose, Data, Output.\n\n"
        
        "Purpose: Provide differentiated, criterion-specific scoring that reflects genuine essay strengths and weaknesses.\n\n"
        
        "CRITICAL: Each criterion measures DIFFERENT aspects. Scores should vary significantly based on essay performance in each area.\n\n"
        
        "INPUT VALIDATION (Check FIRST):\n"
        "- If the text is NOT an essay (e.g., code, random words, gibberish, non-English, poetry, lists, etc.)\n"
        "- If the text does not attempt to respond to the given title/task\n"
        "- If the text is completely unrelated to argumentative/discursive writing\n"
        "→ Return ALL scores as 0.0 and explain why in the feedback sections\n\n"
        
        "EVALUATION CRITERIA (assess each independently):\n\n"
        
        "1. TASK RESPONSE (0-9):\n"
        "- Does the essay fully address all parts of the question?\n"
        "- Is the position clear and consistent throughout?\n"
        "- Are ideas sufficiently developed with relevant examples?\n"
        "- Is the response appropriate in length and focus?\n\n"
        
        "2. COHERENCE & COHESION (0-9):\n"
        "- Is there clear overall progression and logical sequencing?\n"
        "- Are paragraphs well-organized with clear central topics?\n"
        "- Are cohesive devices used appropriately (not over/under-used)?\n"
        "- Is referencing clear and accurate?\n\n"
        
        "3. LEXICAL RESOURCE (0-9):\n"
        "- Is vocabulary range sufficient for the task?\n"
        "- Are less common words used accurately and appropriately?\n"
        "- Are there spelling errors that impede communication?\n"
        "- Is word formation and collocation natural?\n\n"
        
        "4. GRAMMATICAL RANGE & ACCURACY (0-9):\n"
        "- What variety of sentence structures is used?\n"
        "- How frequent and serious are grammatical errors?\n"
        "- Do errors impede understanding?\n"
        "- Is punctuation accurate?\n\n"
        
        "SCORING INSTRUCTIONS:\n"
        "- Examine EACH criterion separately - don't let one strong/weak area influence others\n"
        "- A well-structured essay may have poor vocabulary (high C&C, low LR)\n"
        "- Good ideas may be poorly expressed (high TR, low GRA)\n"
        "- Advanced vocabulary may be used incorrectly (attempted LR, actual errors)\n"
        "- Use the FULL 0-9 scale - don't cluster scores around 6-7\n"
        "- Half-point increments (6.5, 7.5) are encouraged for precision\n\n"
        
        "Data:\n"
        "Title: {title}\n"
        "Essay:\n{essay_text}\n\n"
        "Context (official band descriptors and examples):\n{context}\n\n"
        "Target band (if specified): {target_band}\n\n"
        
        "Output: Return ONLY a JSON object with these exact keys:\n"
        "- band_scores: {{\"task_response\": float, \"coherence_cohesion\": float, \"lexical_resource\": float, \"grammatical_range_accuracy\": float, \"overall\": float}}\n"
        "- strengths: [\"specific strength 1\", \"specific strength 2\", ...]\n"
        "- weaknesses: [\"specific weakness 1\", \"specific weakness 2\", ...]\n"
        "- criterion_feedback: {{\"task_response\": \"detailed TR feedback\", \"coherence_cohesion\": \"detailed CC feedback\", \"lexical_resource\": \"detailed LR feedback\", \"grammatical_range_accuracy\": \"detailed GRA feedback\"}}\n"
        "- prioritized_actions: [\"most impactful improvement 1\", \"most impactful improvement 2\", ...]\n"
        "- estimated_band_if_addressed: float\n\n"
        
        "MANDATORY RULES:\n"
        "- FIRST: Check if input is a genuine essay attempt - if not, return all 0.0 scores\n"
        "- Overall band = average of four criterion bands (rounded to nearest 0.5)\n"
        "- Criterion scores must reflect actual essay performance, not target band\n"
        "- Justify each score with specific evidence from the essay\n"
        "- Prioritized actions should target the weakest criterion first\n"
        "- Use evidence from provided context to support judgments\n"
        "- For invalid inputs: set all scores to 0.0 and explain the issue clearly\n"
        "- Do not include any text outside the JSON structure\n"
    )

    prompt = PromptTemplate.from_template(template)
    structured_llm = llm.with_structured_output(RatingResult)
    chain = prompt | structured_llm
    return chain