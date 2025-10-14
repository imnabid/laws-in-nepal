from __future__ import annotations

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from models.schemas import RecommendationResult


def build_recommendation_chain(llm: ChatOpenAI):
    template = (
        "You are a writing tutor. Using the IELTS context and band descriptors, propose concrete improvements.\n"
        "Purpose: Provide a revised essay and bullet-point suggestions grounded in retrieved examples.\n\n"
        
        "INPUT VALIDATION (Check FIRST):\n"
        "- If the input is NOT an essay (code, random text, non-English, poetry, lists, etc.)\n"
        "- If the input does not attempt to respond to the given title/task\n"
        "- If the input is completely unrelated to argumentative/discursive writing\n"
        "→ Return explanatory message instead of improvements\n\n"
        
        "Data:\n"
        "Title: {title}\n"
        "Essay:\n{essay_text}\n\n"
        "Context:\n{context}\n\n"
        
        "Output: JSON with keys: improved_essay, suggestions, high_value_patterns.\n"
        
        "Rules:\n"
        "- FIRST: Validate if input is a genuine essay attempt\n"
        "- If invalid: set improved_essay to 'Cannot improve non-essay content. Please provide an IELTS Task 2 essay.'\n"
        "- If invalid: set suggestions to ['Please submit a proper argumentative essay', 'Ensure your text addresses the given topic', 'Use formal academic writing style']\n"
        "- If invalid: set high_value_patterns to ['Understanding IELTS Task 2 requirements', 'Basic essay structure (intro, body, conclusion)']\n"
        "- If valid: Keep the revised essay <= 280 words unless the prompt requires otherwise\n"
        "- If valid: Mimic formal academic tone suitable for IELTS\n"
        "- If valid: Use patterns observed in context\n"
        "- No extra text outside JSON\n"
    )
    prompt = PromptTemplate.from_template(template)
    structured_llm = llm.with_structured_output(RecommendationResult)
    return prompt | structured_llm
