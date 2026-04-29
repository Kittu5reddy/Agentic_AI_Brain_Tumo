"""
Clinical Reasoning Agent — OpenAI GPT-4o clinical interpretation.
Receives CV Agent output and generates detailed clinical reasoning.
Integrated with RAG (Retrieval-Augmented Generation) for context-aware analysis.
"""
import json
from openai import OpenAI
from typing import Optional


SYSTEM_PROMPT = """You are an expert neuroradiologist AI assistant. You receive brain tumor segmentation results from a U-Net deep learning model and generate detailed clinical interpretations.

Be factual, structured, and evidence-based. Note that all outputs require doctor review and are not standalone diagnoses.

When medical context is provided, use it to inform your analysis while maintaining focus on the specific patient case.

You MUST respond with valid JSON only (no markdown, no code fences). Use this exact structure:
{
    "clinical_interpretation": "3-4 sentence explanation of findings",
    "possible_tumor_types": ["type1", "type2"],
    "key_observations": ["observation1", "observation2", "observation3"],
    "explainability_notes": "Why the model flagged this region"
}"""


def generate_clinical_reasoning(
    cv_results: dict,
    api_key: str,
    rag_context: Optional[str] = None
) -> dict:
    """
    Use GPT-4o to generate clinical interpretation from CV Agent results.
    Optionally integrates RAG-retrieved medical knowledge.

    Args:
        cv_results: dict with tumor_detected, tumor_area_percent, confidence_score
        api_key: OpenAI API key
        rag_context: Optional context retrieved from medical knowledge base (RAG)

    Returns:
        dict with clinical_interpretation, possible_tumor_types, key_observations, explainability_notes
    """
    # Build user prompt with CV Agent data and optional RAG context
    user_prompt = f"""Brain MRI Segmentation Results:
- Tumor Detected: {cv_results.get('tumor_detected', False)}
- Tumor Area: {cv_results.get('tumor_area_percent', 0):.2f}% of brain slice
- Tumor Area (pixels): {cv_results.get('tumor_area_pixels', 0)} pixels
- Model Confidence Score: {cv_results.get('confidence_score', 0):.4f}
"""

    # Add RAG context if available
    if rag_context and rag_context.strip():
        user_prompt += f"""
Medical Knowledge Base Context (from institutional documents):
{rag_context}

Using both the segmentation results and the medical knowledge provided, generate:
"""
    else:
        user_prompt += """
Based on these segmentation results alone, provide:
"""

    user_prompt += """1. A clinical interpretation (3-4 sentences)
2. Possible tumor types based on size and location heuristics
3. Key observations as bullet points
4. Explainability notes on why the model flagged this region

Respond with JSON only."""

    try:
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=1000,
            response_format={"type": "json_object"},
        )

        result = json.loads(response.choices[0].message.content)

        # Ensure all required fields exist
        return {
            "clinical_interpretation": result.get("clinical_interpretation", "Analysis completed. Please review the segmentation results."),
            "possible_tumor_types": result.get("possible_tumor_types", []),
            "key_observations": result.get("key_observations", []),
            "explainability_notes": result.get("explainability_notes", "Model highlighted regions with high probability of abnormal tissue."),
        }

    except Exception as e:
        print(f"[Reasoning Agent] Error: {e}")
        # Fallback: generate rule-based reasoning
        return _fallback_reasoning(cv_results)


def _fallback_reasoning(cv_results: dict) -> dict:
    """Fallback rule-based reasoning if GPT API fails."""
    tumor_detected = cv_results.get("tumor_detected", False)
    area = cv_results.get("tumor_area_percent", 0)
    confidence = cv_results.get("confidence_score", 0)

    if not tumor_detected:
        return {
            "clinical_interpretation": "No significant tumor mass was detected in this brain MRI slice. The segmentation model did not identify any regions exceeding the detection threshold. This could indicate a normal scan or that the tumor is not visible in this particular slice. Further slices or imaging modalities may be warranted.",
            "possible_tumor_types": [],
            "key_observations": [
                "No tumor region detected above threshold",
                "Brain parenchyma appears within normal limits on this slice",
                "Consider reviewing additional MRI sequences",
            ],
            "explainability_notes": "The U-Net model did not detect any voxel clusters above the 0.5 probability threshold, suggesting no significant abnormality in this slice.",
        }

    # Determine possible types based on size
    tumor_types = ["Glioma", "Meningioma", "Metastasis"]

    size_desc = "small" if area < 5 else ("moderate" if area < 15 else "large")

    interpretation = (
        f"A {size_desc} lesion ({area:.2f}% of the brain slice) has been detected "
        f"with a model confidence of {confidence:.2f}. The segmentation pattern suggests a solid mass with "
        f"relatively well-defined borders. The size and characteristics are consistent with several "
        f"tumor types. Clinical correlation and additional imaging are recommended."
    )

    observations = [
        f"Tumor area occupies {area:.2f}% of the brain slice",
        f"Model confidence: {confidence:.2f}",
        f"Mass appears {'well-defined' if confidence > 0.7 else 'partially defined'}",
    ]

    explainability = (
        f"The U-Net model identified a cluster of voxels with probability values "
        f"exceeding the 0.5 threshold (mean: {confidence:.2f}). This suggests tissue characteristics "
        f"differing from normal brain parenchyma in the FLAIR sequence."
    )

    return {
        "clinical_interpretation": interpretation,
        "possible_tumor_types": tumor_types,
        "key_observations": observations,
        "explainability_notes": explainability,
    }
