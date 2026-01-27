def get_recommendations(results, reasoning):
    """
    Analyzes risk outcomes and reasoning factors to suggest 
    preventive actions aligned with government policy.
    """
    score = results['final_risk_score'][0]
    behavioral_risk = results['behavioral_trend'][0]
    
    recommendations = []

    #CORE RISK CLASSIFICATION
    if "High financial stress due to macro policy/interest rate hikes." in reasoning:
        recommendations.append({
            "action": "Offer Interest Rate Moratorium",
            "justification": "Mitigates the impact of sudden Repo Rate hikes per Scenario 2."
        })

    if "High debt-to-income ratio indicates potential over-leverage." in reasoning:
        recommendations.append({
            "action": "EMI Restructuring Plan",
            "justification": "Reduces monthly burden to prevent behavioral drift toward default."
        })

    # EARLY WARNING LOGIC 
    if behavioral_risk > 0.6:
        recommendations.append({
            "action": "Immediate Credit Counseling",
            "justification": "LSTM detected spending instability; proactive intervention required before 45-day drift."
        })

    #  POLICY-BASED RELIEF 
    if results.get('fairness_mitigation_active'):
        recommendations.append({
            "action": "Apply MSME Credit Scheme Benefits",
            "justification": "Recalibrates risk using government relief programs for registered entities."
        })

    # Default for Low Risk
    if not recommendations and score < 0.3:
        recommendations.append({
            "action": "Maintain Standard Monitoring",
            "justification": "Borrower profiles as low risk with stable behavioral patterns."
        })

    return recommendations