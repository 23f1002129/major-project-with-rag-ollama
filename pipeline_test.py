import json
from patient_data_agent import PatientDataAgent
# Import our new specialized agents
from disease_knowledge_agent import DiagnosisConfirmationAgent
from treatment_agent import GuidelineBasedTreatmentAgent

# --- MOCK DATA ---
# This is our test patient. We will extract this data from a PDF in a real scenario,
# but for testing, we can define it directly.
mock_patient_report = """
Patient Name: John Doe
Age: 52
Gender: Male
Symptoms: Increased thirst (polydipsia), frequent urination (polyuria), unexplained weight loss, and fatigue for the last 3 months.
Lab Results: HbA1c is 8.1%. Fasting Plasma Glucose is 145 mg/dL.
Past Medical History: Hypertension, managed with Lisinopril. No known history of diabetes.
"""



# STEP 1: Extract and structure the patient data
print("--- [Step 1] Agent: PatientDataAgent ---")
patient_agent = PatientDataAgent()
patient_json = patient_agent.extract_patient_data(mock_patient_report)
print(json.dumps(patient_json, indent=2))

# STEP 2: Use RAG to confirm the diagnosis based on guidelines
print("\n--- [Step 2] Agent: DiagnosisConfirmationAgent (with RAG) ---")
diagnosis_agent = DiagnosisConfirmationAgent()
diagnosis_result = diagnosis_agent.confirm_diagnosis(patient_json)
print(json.dumps(diagnosis_result, indent=2))

# STEP 3: Use RAG to suggest a guideline-based treatment plan
# We only proceed if the diagnosis is confirmed.
if diagnosis_result.get("diagnosis_confirmed"):
    print("\n--- [Step 3] Agent: GuidelineBasedTreatmentAgent (with RAG) ---")
    treatment_agent = GuidelineBasedTreatmentAgent()
    treatment_plan = treatment_agent.suggest_treatment(patient_json)
    print(json.dumps(treatment_plan, indent=2))
else:
    print("\n--- [Step 3] Skipped: Diagnosis not confirmed. ---")