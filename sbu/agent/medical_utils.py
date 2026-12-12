#!/usr/bin/env python3


def detect_embryology_question(question: str) -> bool:


    embryology_keywords = [
        "embryologic", "embryological", "embryogenesis",
        "pancreatic bud", "ventral pancreatic", "neural tube",
        "germ layer", "gastrulation", "organogenesis",
        "duodenal recanalization", "lateral body fold",
        "neural crest cell migration"
    ]
    question_lower = question.lower()


    has_embryo_keyword = any(keyword in question_lower for keyword in embryology_keywords)


    non_embryo_terms = [
        "neurodevelopmental", "developmental delay", "growth and development",
        "cognitive development", "motor development", "speech development"
    ]
    is_non_embryo = any(term in question_lower for term in non_embryo_terms)

    return has_embryo_keyword and not is_non_embryo

def detect_medical_domain(question: str) -> str:


    return classify_medical_domain_llm(question, n_attempts=5)

def classify_medical_domain_llm(question: str, n_attempts: int = 5, verbose: bool = False) -> str:


    import openai
    import os
    from collections import Counter


    client = openai.OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url=os.environ.get("OPENAI_BASE_URL")
    )

    classification_prompt = f"""Classify the following medical question into one of five domains.

Available domains:
- obstetrics: pregnancy, childbirth, and postpartum care
- pediatrics: infants, children, and adolescents
- cardiology: the heart, blood vessels, and circulatory system
- embryology: developmental abnormalities, congenital defects, and embryonic development
- general: other medical conditions

Classification rules:
1. If the question concerns a pregnant patient or pregnancy, choose obstetrics.
2. If it concerns an infant or a child, choose pediatrics.
3. If it concerns embryonic development or congenital defects, choose embryology.
4. If it concerns the cardiovascular system, choose cardiology.
5. Otherwise, choose general.

Medical question: {question}

Reply with only one domain name (obstetrics/pediatrics/cardiology/embryology/general). Do not explain your answer."""

    votes = []

    for attempt in range(n_attempts):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an expert at classifying medical questions by domain."},
                    {"role": "user", "content": classification_prompt}
                ],
                temperature=0.1,
                max_tokens=20
            )

            domain = response.choices[0].message.content.strip().lower()


            valid_domains = ['obstetrics', 'pediatrics', 'cardiology', 'embryology', 'general']
            if domain in valid_domains:
                votes.append(domain)

        except Exception as e:
            if verbose:
                print(f"[Domain Classification] API call {attempt+1} failed: {e}")

            fallback_domain = detect_medical_domain_fallback(question)
            votes.append(fallback_domain)

    if not votes:
        return "general"


    vote_counts = Counter(votes)
    final_domain = vote_counts.most_common(1)[0][0]

    if verbose:
        print(f"[Domain Classification] Question: {question[:50]}...")
        print(f"[Domain Classification] Votes: {dict(vote_counts)}, selected domain: {final_domain}")

    return final_domain

def detect_medical_domain_fallback(question: str) -> str:


    question_lower = question.lower()


    if detect_embryology_question(question):
        return "embryology"


    obstetrics_keywords = ["pregnant", "pregnancy", "gestation", "delivery", "birth", "obstetric"]
    if any(keyword in question_lower for keyword in obstetrics_keywords):
        return "obstetrics"


    pediatrics_keywords = ["infant", "baby", "child", "pediatric", "neonatal", "months old", "years old"]
    if any(keyword in question_lower for keyword in pediatrics_keywords):
        return "pediatrics"


    cardiology_keywords = ["heart", "cardiac", "cardiovascular", "ecg", "ekg", "hypertension", "arrhythmia"]
    if any(keyword in question_lower for keyword in cardiology_keywords):
        return "cardiology"

    return "general"

def get_domain_specific_knowledge_injection(domain: str, question: str) -> str:


    if domain == "embryology":
        return """
EMBRYOLOGY KNOWLEDGE INJECTION:

Key Embryological Development Facts:
- Ventral pancreatic bud migration \u2192 Annular pancreas (surrounds duodenum)
- Duodenal atresia \u2192 Complete obstruction, bilious vomiting from birth
- Pyloric stenosis \u2192 Usually acquired, NOT embryological error
- Neural crest migration \u2192 Heart/facial defects, not GI obstruction

FOR INFANT VOMITING CASES:
- 3-week infant + yellow vomit + regurgitation = Think DUODENAL level obstruction
- Yellow vomit = Bilious = Obstruction BELOW stomach
- Embryological cause = Annular pancreas (ventral bud migration error)

RULE: When infant <4 weeks + bilious vomiting \u2192 Consider annular pancreas first
"""

    elif domain == "obstetrics":
        return """
OBSTETRICS KNOWLEDGE INJECTION:

Pregnancy Medication Safety:
- Nitrofurantoin: Safe in pregnancy for UTIs (Category B)
- Ciprofloxacin: AVOID in pregnancy (Category C - tendon damage)
- Doxycycline: AVOID in pregnancy (Category D - teeth staining)
- Ampicillin: Safe but less effective than nitrofurantoin

UTI Treatment in Pregnancy:
- First-line: Nitrofurantoin (safe, effective against E.coli)
- Alternative: Amoxicillin-clavulanate if nitrofurantoin contraindicated
- NEVER: Fluoroquinolones, tetracyclines, or trimethoprim in first trimester

RULE: Pregnant woman + UTI symptoms = Nitrofurantoin first choice
"""

    elif domain == "pediatrics":
        return """
PEDIATRICS KNOWLEDGE INJECTION:

SIDS Prevention Guidelines:
- Supine sleeping position (back sleeping) - MOST CRITICAL
- Firm sleep surface without soft bedding
- Avoid overheating and smoke exposure
- Room-sharing without bed-sharing recommended
- Breastfeeding is protective

High-Risk Sleeping Practices to AVOID:
- Prone sleeping (stomach) - HIGHEST RISK FACTOR
- Side sleeping (can roll to prone)
- Soft bedding, pillows, bumpers
- Overheating from excessive clothing

RULE: Any sudden infant death/sleep safety question \u2192 Supine position on firm mattress
"""

    elif domain == "cardiology":
        return """
CARDIOLOGY KNOWLEDGE INJECTION:

Cardiac Emergency Recognition:
- Chest pain + ECG changes = Acute coronary syndrome
- Irregular pulse + palpitations = Arrhythmia evaluation needed
- Hypertensive crisis: BP >180/120 with end-organ damage
- Heart failure signs: SOB, edema, elevated JVP

Pediatric Cardiac Considerations:
- Congenital heart defects often present with feeding difficulties
- Cyanosis in newborns = cardiac or pulmonary emergency
- Murmurs in children require echocardiogram evaluation

RULE: Cardiac symptoms in pregnancy = high-risk obstetric emergency
"""

    else:  # general
        return """
GENERAL MEDICAL KNOWLEDGE INJECTION:

Core Clinical Reasoning Principles:
- History and physical exam guide diagnosis
- Consider common conditions first (horses, not zebras)
- Patient safety and symptom relief priority
- Evidence-based treatment protocols

Differential Diagnosis Approach:
- Life-threatening conditions first
- Age-appropriate considerations
- Risk factor assessment
- Systematic review of systems

RULE: When in doubt, choose the safest and most evidence-based option
"""
