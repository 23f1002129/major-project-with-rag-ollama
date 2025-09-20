import requests
import json
import re

class DiseaseKnowledgeAgent:
    def __init__(self):
        self.url = "http://localhost:11434/api/generate"
        self.model = "phi3:mini"

    def _call_llm_and_parse(self, prompt: str):
        """Helper function to call the LLM and parse the JSON response."""
        response = requests.post(self.url, json={"model": self.model, "prompt": prompt, "stream": False}, timeout=180)
        response.raise_for_status()
        raw_response_text = response.json().get("response", "")
        print(f"--- [Debug] Raw LLM Response ---\n{raw_response_text}\n------------------------------")
        
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', raw_response_text, re.DOTALL)
        if not json_match:
            json_match = re.search(r'(\{.*?\})', raw_response_text, re.DOTALL)
        
        if json_match:
            json_string = json_match.group(1)
            return json.loads(json_string), raw_response_text
        else:
            raise ValueError(f"No JSON object found in the LLM response: {raw_response_text}")

    def suggest_diseases(self, patient_json: dict) -> dict:
        patient_summary = json.dumps(patient_json, indent=2)
        prompt1 = f"""
        You are a clinical reasoning AI. Based on the patient data below, list the top 3 probable diseases. Use your general medical knowledge.
        STRICT RULES: Respond with ONLY a single, valid JSON object inside a markdown code block. No other text.
        JSON Schema: {{ "probable_diseases": [ {{"name": "Disease1", "reason": "Short reason"}} ] }}
        Patient Data: {patient_summary}
        """
        try:
            parsed_json, _ = self._call_llm_and_parse(prompt1)
            return parsed_json
        except Exception as e:
            print(f"Initial JSON extraction failed: {e}. Attempting self-correction.")
            raw_response_text = e.args[0] if isinstance(e, ValueError) else "No valid response to correct."
            
            prompt2 = f"""
            The following text was supposed to be a single, valid JSON object, but it has a syntax error.
            Please fix the error and return ONLY the corrected, valid JSON object in a markdown code block.
            BROKEN TEXT: --- {raw_response_text} ---
            Return only the corrected JSON. No explanations.
            """
            try:
                corrected_json, _ = self._call_llm_and_parse(prompt2)
                return corrected_json
            except Exception as final_e:
                return {"error": "Self-correction also failed.", "details": str(final_e)}