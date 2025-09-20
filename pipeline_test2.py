import json
from patient_data_agent import PatientDataAgent
# Import the new non-RAG agents
from disease_knowledge_agent2 import DiseaseKnowledgeAgent
from treatment_agent2 import TreatmentRecommendationAgent

# Using the same mock data for a fair comparison
mock_patient_report = """
Patient Name: John Doe
Age: 52
Gender: Male
Symptoms: Increased thirst (polydipsia), frequent urination (polyuria), unexplained weight loss, and fatigue for the last 3 months.
Lab Results: HbA1c is 8.1%. Fasting Plasma Glucose is 145 mg/dL.
Past Medical History: Hypertension, managed with Lisinopril. No known history of diabetes.
"""

print("--- Running NON-RAG Agent Pipeline ---")

# STEP 1: Extract and structure the patient data (this agent is the same)
print("\n--- [Step 1] Agent: PatientDataAgent ---")
patient_agent = PatientDataAgent()
patient_json = patient_agent.extract_patient_data(mock_patient_report)
print(json.dumps(patient_json, indent=2))

if "error" not in patient_json:
    # STEP 2: Suggest diseases without RAG
    print("\n--- [Step 2] Agent: DiseaseKnowledgeAgent (WITHOUT RAG) ---")
    disease_agent = DiseaseKnowledgeAgent()
    disease_suggestions = disease_agent.suggest_diseases(patient_json)
    print(json.dumps(disease_suggestions, indent=2))

    # STEP 3: Suggest treatments without RAG
    if "error" not in disease_suggestions:
        print("\n--- [Step 3] Agent: TreatmentRecommendationAgent (WITHOUT RAG) ---")
        treatment_agent = TreatmentRecommendationAgent()
        treatment_plan = treatment_agent.suggest_treatments(disease_suggestions)
        print(json.dumps(treatment_plan, indent=2))