"""
Risk Assessment Agent — Hybrid rule-based + GPT risk assessment.
Determines severity level, urgency, and neurological risks.
"""
import json
from openai import OpenAI


def _rule_based_assessment(cv_results: dict, reasoning_results: dict) -> dict:
    """
    Primary rule-based risk assessment.

    Rules:
      - area < 2% AND confidence < 0.6 → Low
      - area 2–10% OR confidence 0.6–0.8 → Medium
      - area > 10% OR confidence > 0.8 → High
    """
    area = cv_results.get("tumor_area_percent", 0)
    confidence = cv_results.get("confidence_score", 0)
    tumor_detected = cv_results.get("tumor_detected", False)

    if not tumor_detected:
        return {
            "severity_level": "Low",
            "urgency_level": "Routine",
            "risk_summary": "No tumor detected. Routine follow-up recommended.",
            "neurological_risks": ["No immediate neurological risks identified"],
        }

    # Determine severity
    if area > 10 or confidence > 0.8:
        severity = "High"
    elif area >= 2 or confidence >= 0.6:
        severity = "Medium"
    else:
        severity = "Low"

    # Urgency based on severity
    urgency_map = {
        "High": "Immediate",
        "Medium": "Moderate",
        "Low": "Routine",
    }
    urgency = urgency_map[severity]

    # Neurological risks
    risks = []
    if severity == "High":
        risks = [
            "Elevated intracranial pressure",
            "Potential mass effect on surrounding structures",
            "Risk of neurological deficit progression",
            "Possible seizure activity",
        ]
    elif severity == "Medium":
        risks = [
            "Localized neurological symptoms possible",
            "Headache and cognitive changes",
            "Monitoring for growth recommended",
        ]
    else:
        risks = [
            "Low immediate risk",
            "Periodic imaging surveillance recommended",
        ]

    # Risk summary
    risk_summary = (
        f"Tumor of {area:.2f}% brain area detected with "
        f"{confidence:.2f} confidence. Severity assessed as {severity}. "
        f"{'Immediate neurosurgical consultation recommended.' if severity == 'High' else 'Follow-up imaging and clinical correlation advised.'}"
    )

    return {
        "severity_level": severity,
        "urgency_level": urgency,
        "risk_summary": risk_summary,
        "neurological_risks": risks,
    }


def assess_risk(cv_results: dict, reasoning_results: dict, api_key: str) -> dict:
    """
    Hybrid risk assessment: rule-based primary + GPT enhancement.
    """
    # Start with rule-based assessment
    rule_result = _rule_based_assessment(cv_results, reasoning_results)

    if not cv_results.get("tumor_detected", False):
        return rule_result

    # Enhance with GPT
    try:
        area = cv_results.get("tumor_area_percent", 0)
        confidence = cv_results.get("confidence_score", 0)
        tumor_types = reasoning_results.get("possible_tumor_types", [])

        gpt_prompt = (
            f"Given tumor area {area:.2f}%, confidence {confidence:.4f}, "
            f"type hints {', '.join(tumor_types) if tumor_types else 'unspecified'}, "
            f"assess neurological risk level, urgency, and potential complications in 3 sentences. "
            f"Respond with JSON: {{\"enhanced_risk_summary\": \"...\", \"additional_risks\": [\"...\"]}}."
        )

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are a neuro-oncology risk assessment specialist. Provide concise, evidence-based risk evaluations. Respond with valid JSON only.",
                },
                {"role": "user", "content": gpt_prompt},
            ],
            temperature=0.3,
            max_tokens=500,
            response_format={"type": "json_object"},
        )

        gpt_result = json.loads(response.choices[0].message.content)

        # Merge GPT enhancement with rule-based results
        if gpt_result.get("enhanced_risk_summary"):
            rule_result["risk_summary"] = gpt_result["enhanced_risk_summary"]
        if gpt_result.get("additional_risks"):
            rule_result["neurological_risks"].extend(gpt_result["additional_risks"])

    except Exception as e:
        print(f"[Risk Agent] GPT enhancement failed, using rule-based only: {e}")

    return rule_result
