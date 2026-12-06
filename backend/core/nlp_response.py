from typing import Dict, Any, Optional
from backend.core.decision_system import DecisionResult, DecisionState


def generate_nlp_response(decision_data: Any, question: Optional[str] = None) -> Dict[str, str]:
    """
    Answers natural-language / conversational inquiries based strictly on the
    empirical SatyaDrishti inference result using plain-English, user-friendly language.
    Eliminates opaque technical jargon (model names, raw logits, PRNU/ELA formulas, decision margins).
    """
    # Normalize input to dictionary or DecisionResult
    if hasattr(decision_data, "to_dict"):
        d = decision_data.to_dict()
    elif isinstance(decision_data, dict):
        d = decision_data
    else:
        d = {}

    from backend.core.decision_system import PresentationDecisionPolicy
    confidence = d.get("confidence")
    fake_prob = d.get("fake_probability")
    if fake_prob is not None:
        try:
            fake_prob = float(fake_prob)
        except (ValueError, TypeError):
            fake_prob = None

    original_verdict = d.get("original_verdict") or d.get("originalVerdict")
    is_binary_fallback = bool(d.get("is_binary_fallback") or d.get("isBinaryFallback"))
    raw_primary = d.get("primary_verdict") or d.get("prediction") or d.get("verdict", DecisionState.REAL)
    norm_primary = PresentationDecisionPolicy.normalize_verdict(raw_primary, fake_prob)
    canonical_verdict = PresentationDecisionPolicy.get_canonical_verdict(
        verdict=d.get("verdict"),
        primary_verdict=norm_primary,
        original_verdict=original_verdict,
        is_binary_fallback=is_binary_fallback,
        fake_probability=fake_prob,
    )

    # Obtain or build user_friendly_explanation
    user_friendly = d.get("user_friendly_explanation") or d.get("userFriendlyExplanation")
    if not isinstance(user_friendly, dict) or not user_friendly.get("what_does_this_mean"):
        from backend.agents.explanation_agent import generate_user_friendly_explanation
        user_friendly = generate_user_friendly_explanation(
            verdict=canonical_verdict,
            confidence=confidence,
            confidence_level=d.get("confidence_level") or d.get("confidenceLevel"),
            fake_probability=fake_prob,
            features=d.get("features", {}),
            forensic_evidence=d.get("forensic_evidence", {}),
            evidence_cards=d.get("evidence_cards", []),
            models=d.get("models", []),
            is_binary_fallback=is_binary_fallback,
            disagreement_detected=bool(d.get("disagreement_detected")),
            media_type=d.get("media_type", "image"),
            sequence_aggregation=d.get("sequence_aggregation"),
        )

    question_clean = (question or "Is this a deepfake?").strip()
    q_lower = question_clean.lower()

    verdict_text = user_friendly.get("verdict", canonical_verdict)
    conf_tier = user_friendly.get("confidence_tier", "Moderate")
    what_does_this_mean = user_friendly.get("what_does_this_mean", "")
    what_should_user_do = user_friendly.get("what_should_user_do", "")
    why_limited = user_friendly.get("why_confidence_is_limited")
    findings = user_friendly.get("what_raised_concern", [])

    if verdict_text == "NOT_SUITABLE":
        answer = (
            "This media is not suitable for facial authenticity analysis because no recognizable human face was detected. "
            "Please upload a clear image or video containing a visible human face."
        )
    elif any(k in q_lower for k in ("what should", "what do i do", "what can i do", "action", "next step", "recommend")):
        answer = what_should_user_do
    elif any(k in q_lower for k in ("why confidence", "why limited", "unsure", "limitation", "conflict", "borderline")):
        if why_limited:
            answer = f"{why_limited} {what_should_user_do}"
        else:
            answer = f"Confidence is {conf_tier.lower()} because multiple independent forensic indicators consistently evaluated this media without contradiction."
    elif any(k in q_lower for k in ("what raised concern", "what did you find", "findings", "anomalies", "evidence", "details")):
        if findings:
            bullet_points = "\n".join(f"• {f['title']}: {f['explanation']}" for f in findings)
            answer = f"Key Forensic Findings:\n{bullet_points}\n\nOverall: {what_does_this_mean}"
        else:
            answer = what_does_this_mean
    else:
        # Default comprehensive explanation
        tier_str = f" ({conf_tier} Confidence)" if conf_tier != "Not Performed" else ""
        answer = (
            f"Based on SatyaDrishti forensic analysis, this media is classified as {verdict_text}{tier_str}.\n\n"
            f"{what_does_this_mean}\n\n"
            f"Recommendation: {what_should_user_do}"
        )

    return {
        "question": question_clean,
        "answer": answer,
        "prediction": canonical_verdict,
        "verdict": canonical_verdict,
        "canonical_verdict": canonical_verdict,
        "primary_verdict": norm_primary,
        "original_verdict": original_verdict,
        "is_binary_fallback": is_binary_fallback,
        "reliability_warning": d.get("reliability_warning"),
        "user_friendly_explanation": user_friendly,
        "grounded": True,
        "abstention": False,
    }


