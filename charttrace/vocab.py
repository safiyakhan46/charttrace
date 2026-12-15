"""Clinical vocabulary used to generate synthetic notes and to map mentions to codes.

Codes: SNOMED CT + ICD-10-CM for conditions, RxNorm ingredient RxCUIs for
medications, LOINC + UCUM for observations. All patients are synthetic.
"""

CONDITIONS = {
    "hypertension": {"snomed": "38341003", "icd10": "I10", "display": "Essential hypertension",
                     "surface": ["hypertension", "HTN", "high blood pressure"]},
    "t2dm": {"snomed": "44054006", "icd10": "E11.9", "display": "Type 2 diabetes mellitus",
             "surface": ["type 2 diabetes", "T2DM", "DM2", "type II diabetes"]},
    "asthma": {"snomed": "195967001", "icd10": "J45.909", "display": "Asthma",
               "surface": ["asthma"]},
    "hyperlipidemia": {"snomed": "55822004", "icd10": "E78.5", "display": "Hyperlipidemia",
                       "surface": ["hyperlipidemia", "HLD", "high cholesterol"]},
    "ckd": {"snomed": "709044004", "icd10": "N18.9", "display": "Chronic kidney disease",
            "surface": ["chronic kidney disease", "CKD"]},
    "afib": {"snomed": "49436004", "icd10": "I48.91", "display": "Atrial fibrillation",
             "surface": ["atrial fibrillation", "AFib", "a-fib"]},
    "copd": {"snomed": "13645005", "icd10": "J44.9", "display": "Chronic obstructive pulmonary disease",
             "surface": ["COPD", "chronic obstructive pulmonary disease"]},
    "heart_failure": {"snomed": "84114007", "icd10": "I50.9", "display": "Heart failure",
                      "surface": ["heart failure", "CHF", "congestive heart failure"]},
    "hypothyroidism": {"snomed": "40930008", "icd10": "E03.9", "display": "Hypothyroidism",
                       "surface": ["hypothyroidism"]},
    "gerd": {"snomed": "235595009", "icd10": "K21.9", "display": "Gastro-oesophageal reflux disease",
             "surface": ["GERD", "acid reflux", "gastroesophageal reflux disease"]},
}

# Symptoms used only as negated distractors ("denies chest pain").
NEGATABLE_SYMPTOMS = ["chest pain", "shortness of breath", "fever", "palpitations",
                      "nausea", "dizziness", "cough", "leg swelling"]

MEDICATIONS = {
    "metformin": {"rxnorm": "6809", "brand": "Glucophage", "display": "Metformin", "doses": ["500 mg", "850 mg", "1000 mg"],
                  "treats": "t2dm"},
    "insulin_glargine": {"rxnorm": "274783", "display": "Insulin glargine", "doses": ["10 units", "20 units"],
                         "treats": "t2dm", "surface": "insulin glargine"},
    "lisinopril": {"rxnorm": "29046", "brand": "Zestril", "display": "Lisinopril", "doses": ["10 mg", "20 mg", "40 mg"],
                   "treats": "hypertension"},
    "amlodipine": {"rxnorm": "17767", "brand": "Norvasc", "display": "Amlodipine", "doses": ["5 mg", "10 mg"],
                   "treats": "hypertension"},
    "atorvastatin": {"rxnorm": "83367", "brand": "Lipitor", "display": "Atorvastatin", "doses": ["20 mg", "40 mg", "80 mg"],
                     "treats": "hyperlipidemia"},
    "albuterol": {"rxnorm": "435", "brand": "Ventolin", "display": "Albuterol", "doses": ["90 mcg"],
                  "treats": "asthma", "freq_override": ["PRN", "as needed"]},
    "tiotropium": {"rxnorm": "274535", "brand": "Spiriva", "display": "Tiotropium", "doses": ["18 mcg"], "treats": "copd"},
    "apixaban": {"rxnorm": "1364430", "brand": "Eliquis", "display": "Apixaban", "doses": ["5 mg", "2.5 mg"], "treats": "afib"},
    "furosemide": {"rxnorm": "4603", "brand": "Lasix", "display": "Furosemide", "doses": ["20 mg", "40 mg"],
                   "treats": "heart_failure"},
    "levothyroxine": {"rxnorm": "10582", "brand": "Synthroid", "display": "Levothyroxine", "doses": ["50 mcg", "75 mcg", "100 mcg"],
                      "treats": "hypothyroidism"},
    "omeprazole": {"rxnorm": "7646", "brand": "Prilosec", "display": "Omeprazole", "doses": ["20 mg", "40 mg"], "treats": "gerd"},
}

# Canonical frequency -> surface variants
FREQUENCIES = {
    "once daily": ["daily", "once daily", "QD", "every morning"],
    "twice daily": ["BID", "twice daily", "twice a day"],
    "at bedtime": ["at bedtime", "QHS", "nightly"],
    "as needed": ["PRN", "as needed"],
}

OBSERVATIONS = {
    "systolic_bp": {"loinc": "8480-6", "display": "Systolic blood pressure", "unit": "mm[Hg]"},
    "diastolic_bp": {"loinc": "8462-4", "display": "Diastolic blood pressure", "unit": "mm[Hg]"},
    "heart_rate": {"loinc": "8867-4", "display": "Heart rate", "unit": "/min"},
    "temperature": {"loinc": "8310-5", "display": "Body temperature", "unit": "Cel"},
    "spo2": {"loinc": "59408-5", "display": "Oxygen saturation by pulse oximetry", "unit": "%"},
    "hba1c": {"loinc": "4548-4", "display": "Hemoglobin A1c", "unit": "%"},
    "creatinine": {"loinc": "2160-0", "display": "Creatinine [Mass/volume] in Serum or Plasma", "unit": "mg/dL"},
    "ldl": {"loinc": "13457-7", "display": "LDL cholesterol (calculated)", "unit": "mg/dL"},
    "tsh": {"loinc": "3016-3", "display": "Thyrotropin [Units/volume] in Serum or Plasma", "unit": "m[IU]/L"},
}

# Lookup tables built once
SNOMED_TO_KEY = {v["snomed"]: k for k, v in CONDITIONS.items()}
RXNORM_TO_KEY = {v["rxnorm"]: k for k, v in MEDICATIONS.items()}
LOINC_TO_KEY = {v["loinc"]: k for k, v in OBSERVATIONS.items()}


def canonical_frequency(text: str):
    t = text.strip().lower()
    for canon, variants in FREQUENCIES.items():
        if t == canon or t in (v.lower() for v in variants):
            return canon
    return None
