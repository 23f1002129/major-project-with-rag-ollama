import json
# Import the functions from our updated query script
from pipeline_query import search, call_ollama

class DiagnosisConfirmationAgent:
    def confirm_diagnosis(self, patient_json: dict) -> dict:
        """Confirms a diagnosis using RAG context from clinical guidelines."""
        
        # 1. Formulate a search query for the RAG system
        symptoms = ", ".join(patient_json.get("Symptoms", []))
        lab_results = json.dumps(patient_json.get("Lab Results", {}))
        search_query = f"Diagnostic criteria for Type 2 Diabetes based on symptoms like {symptoms} and lab results like {lab_results}"
        
        # 2. Retrieve relevant context from the knowledge base
        rag_context_hits = search(search_query)
        rag_context = "\n\n---\n\n".join([hit['content'] for hit in rag_context_hits])

        # 3. Build a prompt for the Ollama model, including the context
        patient_summary = json.dumps(patient_json, indent=2)
        prompt = f"""You are a clinical logic AI. Your task is to determine if the patient's data meets the diagnostic criteria for Type 2 Diabetes based ONLY on the provided CONTEXT from official guidelines.

CONTEXT FROM GUIDELINES:
---
{rag_context}
---

PATIENT DATA:
{patient_summary}

STRICT RULES:
1. Analyze the PATIENT DATA against the criteria in the CONTEXT.
2. Respond in valid JSON format only.
3. Use this JSON schema: {{ "diagnosis_confirmed": boolean, "reason": "Explain your reasoning by citing specific lab values from the patient data and criteria from the context." }}

Respond with JSON only. No extra text.
"""
        # 4. Call the Ollama model and get the structured output
        response_text = call_ollama(prompt)
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            return {"error": "Failed to parse LLM response as JSON", "raw_output": response_text}