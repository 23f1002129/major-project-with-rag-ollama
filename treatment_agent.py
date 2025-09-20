import json
from pipeline_query import search, call_ollama

class GuidelineBasedTreatmentAgent:
    def suggest_treatment(self, patient_json: dict) -> dict:
        """Suggests a treatment plan using RAG context from clinical guidelines."""
        
        # 1. Formulate a search query
        search_query = "First-line and second-line treatment algorithm for Type 2 Diabetes management"
        
        # 2. Retrieve context
        rag_context_hits = search(search_query)
        rag_context = "\n\n---\n\n".join([hit['content'] for hit in rag_context_hits])

        # 3. Build the prompt
        patient_summary = json.dumps(patient_json, indent=2)
        prompt = f"""You are a clinical treatment planning AI. Your task is to create a step-by-step treatment plan for a patient with Type 2 Diabetes, STRICTLY following the treatment algorithm described in the provided CONTEXT from official guidelines.

CONTEXT FROM GUIDELINES:
---
{rag_context}
---

PATIENT DATA:
{patient_summary}

STRICT RULES:
1. Base your plan on the algorithm in the CONTEXT (e.g., first-line therapy, criteria for adding a second agent).
2. Respond in valid JSON format only.
3. Use this JSON schema: {{ "treatment_plan": {{ "initial_therapy": "Describe the first-line treatment.", "next_steps": "Describe what to do if initial therapy is not sufficient." }}, "citations": ["List the source documents from the context."] }}
Note: For citations, use the 'source' field from the context.

Respond with JSON only. No extra text.
"""
        # 4. Call the Ollama model
        response_text = call_ollama(prompt)
        try:
            # Add citations to the response
            response_json = json.loads(response_text)
            response_json["citations"] = list(set([hit['source'] for hit in rag_context_hits]))
            return response_json
        except json.JSONDecodeError:
            return {"error": "Failed to parse LLM response as JSON", "raw_output": response_text}