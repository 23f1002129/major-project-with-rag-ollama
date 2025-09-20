import requests
import json
import re

class PatientDataAgent:
    def __init__(self):
        self.url = "http://localhost:11434/api/generate"
        self.model = "mistral"

    def _call_llm_and_parse(self, prompt: str):
        """Helper function to call the LLM and attempt to parse the JSON response."""
        response = requests.post(self.url, json={"model": self.model, "prompt": prompt, "stream": False})
        response.raise_for_status()  # Raise an exception for bad status codes (like 404 or 500)
        
        raw_response_text = response.json().get("response", "")
        print(f"--- [Debug] Raw LLM Response ---\n{raw_response_text}\n------------------------------")
        
        # Use regex to find a JSON block, which helps strip out extra text from the LLM.
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', raw_response_text, re.DOTALL)
        if not json_match:
            json_match = re.search(r'(\{.*?\})', raw_response_text, re.DOTALL)
        
        if json_match:
            json_string = json_match.group(1)
            # Try to parse the found JSON string
            return json.loads(json_string), raw_response_text
        else:
            # Raise an error if no JSON is found at all
            raise ValueError("No JSON object found in the LLM response")

    def extract_patient_data(self, raw_text: str) -> dict:
        # First attempt to extract JSON
        prompt1 = f"""
        You are a medical assistant AI. Extract the following fields from the report: Patient Name, Age, Gender, Symptoms (list of strings), Lab Results (JSON object), and Past Medical History.
        STRICT RULES: You must respond with ONLY a single, valid JSON object inside a markdown code block. Do not include any other text or explanations.

        Medical Report:
        {raw_text[:2500]}
        """
        
        try:
            # Try the first prompt
            parsed_json, _ = self._call_llm_and_parse(prompt1)
            return parsed_json
        except Exception as e:
            print(f"Initial JSON extraction failed: {e}. Attempting self-correction.")
            
            # If the first attempt fails, get the raw text (which is the second item our helper returns)
            raw_response_text = e.args[0] if isinstance(e, ValueError) else "No valid response to correct."
            
            # Second attempt: Self-correction prompt
            prompt2 = f"""
            The following text was supposed to be a single, valid JSON object, but it has a syntax error.
            Please fix the error and return ONLY the corrected, valid JSON object in a markdown code block.
            
            BROKEN TEXT:
            ---
            {raw_response_text}
            ---
            
            Return only the corrected JSON. No explanations, just the JSON object.
            """
            try:
                # Try the correction prompt
                corrected_json, _ = self._call_llm_and_parse(prompt2)
                return corrected_json
            except Exception as final_e:
                return {"error": "Self-correction also failed.", "details": str(final_e)}