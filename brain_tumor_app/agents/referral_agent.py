"""
Referral & Recommendation Agent — GPT-4o powered specialist referral.
Generates specialist recommendations, tests, treatment suggestions, and urgency.
"""
import json
from openai import OpenAI


SYSTEM_PROMPT = """You are a medical case manager AI. Based on brain tumor analysis results, recommend specialists, diagnostic tests, and treatment pathways.

All suggestions are non-final and require doctor approval. You are assisting, not diagnosing.

You MUST respond with valid JSON only (no markdown, no code fences). Use this exact structure:
{
    "recommended_specialist": "Neurologist / Neurosurgeon / Oncologist / Neuro-oncologist",
    "recommended_tests": ["test1", "test2", "test3"],
    "treatment_suggestions": ["suggestion1", "suggestion2"],
    "urgency_level": "Immediate / Moderate / Routine",
    "follow_up_timeline": "e.g., Within 48 hours"
}"""


def generate_referral(cv_results: dict, reasoning_results: dict, risk_results: dict, api_key: str) -> dict:
    """
    Use GPT-4o to generate specialist referrals and recommendations.

    Args:
        cv_results: dict from CV Agent
        reasoning_results: dict from Reasoning Agent
        risk_results: dict from Risk Agent
        api_key: OpenAI API key

    Returns:
        dict with recommended_specialist, recommended_tests, treatment_suggestions,
        urgency_level, follow_up_timeline
    """
    tumor_detected = cv_results.get("tumor_detected", False)

    if not tumor_detected:
        return {
            "recommended_specialist": "Primary Care Physician",
            "recommended_tests": ["Follow-up MRI in 6-12 months", "Routine neurological examination"],
            "treatment_suggestions": ["No immediate treatment required", "Continue monitoring"],
            "urgency_level": "Routine",
            "follow_up_timeline": "Within 6-12 months",
        }

    user_prompt = f"""Brain Tumor Analysis Summary:

CV Agent Results:
- Tumor Detected: {cv_results.get('tumor_detected')}
- Tumor Area: {cv_results.get('tumor_area_percent', 0):.2f}% of brain slice
- Confidence Score: {cv_results.get('confidence_score', 0):.4f}

Clinical Reasoning:
- Interpretation: {reasoning_results.get('clinical_interpretation', 'N/A')}
- Possible Types: {', '.join(reasoning_results.get('possible_tumor_types', []))}
- Key Observations: {'; '.join(reasoning_results.get('key_observations', []))}

Risk Assessment:
- Severity: {risk_results.get('severity_level', 'Unknown')}
- Urgency: {risk_results.get('urgency_level', 'Unknown')}
- Risk Summary: {risk_results.get('risk_summary', 'N/A')}

Based on this complete analysis, provide specialist referral, recommended diagnostic tests, treatment pathways, urgency level, and follow-up timeline. Respond with JSON only."""

    try:
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=800,
            response_format={"type": "json_object"},
        )

        result = json.loads(response.choices[0].message.content)

        return {
            "recommended_specialist": result.get("recommended_specialist", "Neurologist"),
            "recommended_tests": result.get("recommended_tests", []),
            "treatment_suggestions": result.get("treatment_suggestions", []),
            "urgency_level": result.get("urgency_level", risk_results.get("urgency_level", "Moderate")),
            "follow_up_timeline": result.get("follow_up_timeline", "Within 1 week"),
        }

    except Exception as e:
        print(f"[Referral Agent] Error: {e}")
        return _fallback_referral(cv_results, risk_results)


def _fallback_referral(cv_results: dict, risk_results: dict) -> dict:
    """Fallback rule-based referral if GPT API fails."""
    severity = risk_results.get("severity_level", "Medium")
    area = cv_results.get("tumor_area_percent", 0)

    # Specialist based on severity
    if severity == "High":
        specialist = "Neurosurgeon"
        urgency = "Immediate"
        timeline = "Within 24-48 hours"
        tests = [
            "MRI with Gadolinium contrast",
            "CT scan for calcification assessment",
            "PET scan for metabolic activity",
            "Stereotactic biopsy",
            "Complete blood panel",
            "Neurological function assessment",
        ]
        treatments = [
            "Surgical resection evaluation (requires neurosurgical consultation)",
            "Consider corticosteroids for edema management",
            "Antiepileptic medication if seizures present",
            "Radiation therapy planning consultation",
            "Chemotherapy evaluation (pending histopathology)",
        ]
    elif severity == "Medium":
        specialist = "Neuro-oncologist"
        urgency = "Moderate"
        timeline = "Within 1-2 weeks"
        tests = [
            "MRI with Gadolinium contrast",
            "MR Spectroscopy",
            "Perfusion MRI",
            "Neuropsychological assessment",
            "Blood markers panel",
        ]
        treatments = [
            "Close monitoring with serial imaging",
            "Consider stereotactic biopsy for definitive diagnosis",
            "Symptom management as needed",
            "Multidisciplinary tumor board review",
        ]
    else:
        specialist = "Neurologist"
        urgency = "Routine"
        timeline = "Within 4-6 weeks"
        tests = [
            "Follow-up MRI in 3-6 months",
            "Routine neurological examination",
            "Cognitive function assessment",
        ]
        treatments = [
            "Active surveillance with periodic imaging",
            "Symptomatic treatment if headaches present",
            "Lifestyle and wellness monitoring",
        ]

    return {
        "recommended_specialist": specialist,
        "recommended_tests": tests,
        "treatment_suggestions": treatments,
        "urgency_level": urgency,
        "follow_up_timeline": timeline,
    }
