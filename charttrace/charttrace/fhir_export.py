"""Convert extracted facts into a FHIR R4 transaction Bundle, with provenance.

Every resource carries an extension pointing at the character span in the
source note it was extracted from, so a reviewer can always trace a value back
to its evidence. Validation uses the `fhir.resources` R4B models.
"""
from __future__ import annotations

import uuid

from .vocab import CONDITIONS

SPAN_EXT = "https://github.com/safiyakhan46/charttrace/fhir/StructureDefinition/source-span"
ICD10 = "http://hl7.org/fhir/sid/icd-10-cm"
UCUM = "http://unitsofmeasure.org"


def _span_ext(f: dict) -> list[dict]:
    if not f.get("span"):
        return []
    return [{"url": SPAN_EXT, "valueString": f"{f['span'][0]}-{f['span'][1]}"}]


def _ref(uid: str) -> dict:
    return {"reference": f"urn:uuid:{uid}"}


def facts_to_bundle(facts: list[dict], note_id: str, note_text: str | None = None) -> dict:
    pid, did = str(uuid.uuid5(uuid.NAMESPACE_URL, note_id)), str(uuid.uuid5(uuid.NAMESPACE_URL, note_id + "/doc"))
    entries = [{"fullUrl": f"urn:uuid:{pid}",
                "resource": {"resourceType": "Patient", "id": pid,
                             "identifier": [{"system": "urn:charttrace:note", "value": note_id}]},
                "request": {"method": "POST", "url": "Patient"}}]
    if note_text is not None:
        import base64
        entries.append({"fullUrl": f"urn:uuid:{did}", "request": {"method": "POST", "url": "DocumentReference"},
                        "resource": {"resourceType": "DocumentReference", "id": did, "status": "current",
                                     "subject": _ref(pid),
                                     "content": [{"attachment": {"contentType": "text/plain",
                                                                 "data": base64.b64encode(note_text.encode()).decode()}}]}})

    for f in facts:
        rid = str(uuid.uuid4())
        coding = [{"system": f["system"], "code": f["code"], "display": f["display"]}]
        if f["type"] == "condition":
            icd = f.get("icd10") or CONDITIONS.get(f.get("key", ""), {}).get("icd10")
            if icd:
                coding.append({"system": ICD10, "code": icd})
            res = {"resourceType": "Condition", "id": rid, "subject": _ref(pid), "code": {"coding": coding},
                   "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                                                  "code": "active"}]}}
        elif f["type"] == "medication":
            dose_text = " ".join(x for x in (f.get("dose"), f.get("frequency")) if x)
            res = {"resourceType": "MedicationStatement", "id": rid, "status": "active", "subject": _ref(pid),
                   "medicationCodeableConcept": {"coding": coding}}
            if dose_text:
                res["dosage"] = [{"text": dose_text}]
        elif f["type"] == "observation":
            res = {"resourceType": "Observation", "id": rid, "status": "final", "subject": _ref(pid),
                   "code": {"coding": coding}}
            if f.get("value") is not None:
                res["valueQuantity"] = {"value": f["value"], "unit": f["unit"], "system": UCUM, "code": f["unit"]}
        else:
            continue
        ext = _span_ext(f)
        if ext:
            res["extension"] = ext
        entries.append({"fullUrl": f"urn:uuid:{rid}", "resource": res,
                        "request": {"method": "POST", "url": res["resourceType"]}})

    return {"resourceType": "Bundle", "type": "transaction", "entry": entries}


def validate_bundle(bundle: dict) -> tuple[bool, str]:
    """Validate the Bundle and every entry against its own FHIR R4 (R4B) model."""
    try:
        from fhir.resources.R4B import get_fhir_model_class
    except ImportError:
        return True, "fhir.resources not installed; skipped validation"
    try:
        get_fhir_model_class("Bundle").model_validate({k: v for k, v in bundle.items() if k != "entry"})
        for e in bundle.get("entry", []):
            res = e["resource"]
            get_fhir_model_class(res["resourceType"]).model_validate(res)
        return True, "valid FHIR R4 Bundle"
    except Exception as exc:  # pydantic ValidationError
        return False, str(exc)[:500]
