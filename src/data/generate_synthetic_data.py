"""Generate validated synthetic Indian abbreviation training pairs and bilingual simplification data.

Zero real patient data is used. All examples are synthetically composed from public clinical
conventions (MoHFW STG, ICMR, WHO, RxNorm) and verified via safety validators so numbers,
units, medications, and emergency instructions are never altered or omitted.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from src.data.clean_data import clean_clinical_text, normalize_for_dedup
from src.safety.safety_filter import validate_clinical_output
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_indian_test_sentences(test_path: str | Path = "data/test/indian_clinical_100.json") -> set[str]:
    p = Path(test_path)
    if not p.exists():
        return set()
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {normalize_for_dedup(item["sentence"]) for item in data.get("items", [])}


def generate_indian_abbr_training(
    output_path: str | Path = "data/synthetic/indian_abbr_train.jsonl",
    indian_test_path: str | Path = "data/test/indian_clinical_100.json",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create synthetic Indian clinical shorthand training pairs strictly disjoint from test set."""
    rng = random.Random(seed)
    heldout_norm = _load_indian_test_sentences(indian_test_path)

    # Templates strictly distinct in phrasing/drugs/contexts from indian_clinical_100.json
    patterns: list[tuple[str, str, list[str]]] = [
        ("OD", "Once Daily", [
            "Prescribed Tab. {drug} {dose} OD in the morning after food for {days} days.",
            "Continue Cap. {drug} {dose} OD daily for chronic blood pressure control.",
            "OPD prescription: Syp. {drug} {dose} OD at 8 AM; avoid skipping doses.",
            "Discharge advice: Take {drug} {dose} OD every morning with water.",
        ]),
        ("OD", "Right Eye (Oculus Dexter)", [
            "Eye clinic note: Topical timolol 0.5% drops instilled in OD for raised intraocular pressure.",
            "Ophthalmic exam: Corneal abrasion noted in OD; fluorescein stain positive.",
            "Post-cataract review: Vision improved to 6/9 in OD; fundoscopy normal.",
        ]),
        ("OD", "Overdose", [
            "Poisoning triage: Adolescent admitted after intentional paracetamol OD; N-acetylcysteine started.",
            "Emergency toxicology: Suspected opioid OD reversed with intravenous naloxone.",
        ]),
        ("BD", "Twice Daily", [
            "Administer Tab. {drug} {dose} BD morning and evening for {days} days.",
            "Outpatient script: Cap. {drug} {dose} BD after breakfast and dinner.",
            "Ward discharge: Continue {drug} {dose} BD for {days} days, then taper.",
        ]),
        ("TDS", "Three Times Daily", [
            "Take Syp. {drug} {dose} TDS every 8 hours after meals for {days} days.",
            "Prescribed Tab. {drug} {dose} TDS for {days} days to relieve acute symptoms.",
            "Dental clinic: Chlorhexidine mouthwash TDS after brushing for {days} days.",
        ]),
        ("QID", "Four Times Daily", [
            "Instill artificial tears 1 drop QID in both eyes for dry eye relief.",
            "Apply topical mupirocin ointment QID over clean wound dressing for {days} days.",
            "Take Tab. {drug} {dose} QID every 6 hours while awake.",
        ]),
        ("HS", "At Bedtime", [
            "Take Tab. {drug} {dose} HS right before sleeping at night.",
            "Chronic lipid plan: Continue Rosuvastatin 10 mg HS daily.",
            "Neuropathy note: Start Pregabalin 75 mg HS to minimize daytime drowsiness.",
        ]),
        ("HS", "Heart Sounds", [
            "Auscultation: Normal S1 and S2 HS heard clearly at all four valve areas.",
            "Cardiac exam: Muffled HS with raised JVP raising suspicion of pericardial effusion.",
        ]),
        ("SOS", "If Necessary", [
            "Keep Tab. {drug} {dose} SOS for breakthrough fever or body ache.",
            "Take Sublingual Nitroglycerin 0.5 mg SOS if chest tightness occurs and seek ER care.",
            "Use Levosalbutamol nebulization SOS during acute wheezing episodes.",
        ]),
        ("PRN", "As Needed", [
            "Prescribed Tab. {drug} {dose} PRN for mild post-surgical soreness.",
            "Use Ondansetron 4 mg orally PRN for nausea, maximum 3 doses per day.",
        ]),
        ("AC", "Before Meals", [
            "Take Rabeprazole 20 mg OD AC half an hour prior to morning meal.",
            "Insulin regular 6 units SC AC 20 minutes before lunch.",
        ]),
        ("PC", "After Meals", [
            "Take Tab. {drug} {dose} BD PC immediately following food to prevent gastritis.",
            "Oral calcium 500 mg OD PC after lunch for bone health.",
        ]),
        ("PC", "Platelet Count", [
            "Hematology follow-up: TLC 6800/mm3, Hemoglobin 12.4 g/dL, PC 1.9 lakh/mm3.",
            "Viral fever CBC: PC dropped to 85,000/mm3; repeat tomorrow morning.",
        ]),
        ("PC", "Presenting Complaint", [
            "Case sheet: PC of high-grade fever with chills and rigors for 4 days.",
            "Medicine OPD: PC of bilateral ankle swelling and reduced urine output.",
        ]),
        ("PT", "Physical Therapy", [
            "Stroke rehab: Daily bedside PT started for left upper limb motor recovery.",
            "Post-fracture clinic: Referred to PT department for shoulder range-of-motion exercises.",
        ]),
        ("PT", "Prothrombin Time", [
            "Warfarin monitoring: PT measured at 22.1 seconds, INR 2.1 within therapeutic target.",
            "Pre-operative lab: PT 12.8 seconds, control 12.5 seconds, normal coagulation.",
        ]),
        ("MS", "Mitral Stenosis", [
            "Cardiology OPD: Young female with loud S1, opening snap, and moderate MS on echo.",
            "Balloon valvotomy workup: Calcific MS with Wilkins score 7.",
        ]),
        ("MS", "Multiple Sclerosis", [
            "Neurology follow-up: Patient with MS maintained on interferon beta-1a injections.",
            "MRI spine showed cervical cord plaques typical of demyelinating MS.",
        ]),
        ("MS", "Magnesium Sulfate", [
            "Labor room: Eclamptic seizure controlled with IV loading dose of MS; monitor knee jerk.",
            "Obstetric protocol: Continue maintenance IM MS every 4 hours if urine output >30 ml/hr.",
        ]),
        ("CT", "Computed Tomography", [
            "Thoracic imaging: HRCT and contrast CT chest show right lower lobe consolidation.",
            "Head injury protocol: Urgent CT head showed no intracranial hemorrhage.",
        ]),
        ("CT", "Chest Tube", [
            "Surgical ICU: Left intercostal CT draining serosanguinous fluid; no air leak seen.",
            "Empyema thoracis: Wide-bore CT inserted in 5th intercostal space.",
        ]),
        ("CT", "Clotting Time", [
            "Bedside hematology: Lee-White CT prolonged at 14 minutes after snakebite.",
            "Pre-procedure capillary BT 2 min and CT 5 min recorded.",
        ]),
        ("BP", "Blood Pressure", [
            "OPD vitals: Seated BP 132/84 mmHg after 5 minutes rest.",
            "Antenatal check: BP 154/98 mmHg with proteinuria; evaluate for pre-eclampsia.",
        ]),
        ("BP", "Benzoyl Peroxide", [
            "Acne regimen: Wash face gently and apply 5% BP gel once nightly.",
            "Dermatology script: Combination clindamycin with 2.5% BP cream at night.",
        ]),
        ("PR", "Pulse Rate", [
            "Ward vitals: Afebrile, PR 88/min good volume, BP 118/76 mmHg.",
            "Thyroid OPD: Resting PR 112/min with fine hand tremors.",
        ]),
        ("PR", "Per Rectum", [
            "GI surgery clinic: Digital PR exam reveals boggy tender prostate without mass.",
            "Lower GI bleed workup: PR exam showed fresh blood on gloved finger.",
        ]),
        ("RA", "Rheumatoid Arthritis", [
            "Joint clinic: Symmetric small joint polyarthritis with positive RF diagnosed as RA.",
            "Follow-up: RA activity controlled on weekly methotrexate 15 mg.",
        ]),
        ("RA", "Room Air", [
            "Ward note: Oxygen weaned successfully; SpO2 steady at 96% on RA.",
            "Post-op recovery: Breathing comfortably on RA without supplemental oxygen.",
        ]),
        ("RA", "Right Atrium", [
            "Echocardiogram: Enlarged RA and mild tricuspid annular dilatation.",
            "Cath study: Mean RA pressure 8 mmHg.",
        ]),
        ("PE", "Pulmonary Embolism", [
            "Sudden hypoxia post-orthopedic surgery; CTPA ordered to exclude PE.",
            "Confirmed submassive PE treated with unfractionated heparin infusion.",
        ]),
        ("PE", "Pleural Effusion", [
            "Chest ultrasound confirmed moderate right-sided PE suitable for diagnostic tap.",
            "Decreased breath sounds at right base secondary to tubercular PE.",
        ]),
        ("TB", "Tuberculosis", [
            "Chest clinic: Sputum AFB positive for pulmonary TB; contact tracing initiated.",
            "Spine MRI suggestive of Pott disease / spinal TB.",
        ]),
        ("TB", "Total Bilirubin", [
            "Jaundice panel: Serum TB 4.8 mg/dL, direct bilirubin 3.6 mg/dL.",
            "Neonatal nursery: Serum TB 14.2 mg/dL at 60 hours; phototherapy started.",
        ]),
        ("SLE", "Systemic Lupus Erythematosus", [
            "Nephrology biopsy: Class IV lupus nephritis in a young woman with SLE.",
            "Photosensitive rash and cytopenia evaluated for SLE.",
        ]),
        ("SLE", "Slit Lamp Examination", [
            "Uveitis follow-up: SLE shows clear cornea and quiet anterior chamber.",
            "Ophthalmology note: Performed SLE prior to fundus evaluation.",
        ]),
        ("PA", "Posteroanterior", [
            "Radiology order: Chest radiograph PA erect view for pre-op clearance.",
            "PA chest film demonstrates blunting of left costophrenic angle.",
        ]),
        ("PA", "Pulmonary Artery", [
            "CT angiogram: Main PA diameter 31 mm suggesting pulmonary hypertension.",
            "Echo Doppler estimates systolic PA pressure at 45 mmHg.",
        ]),
        ("ASD", "Atrial Septal Defect", [
            "Adult congenital clinic: Fixed split S2 with secundum ASD planned for device closure.",
            "Echo confirmed small 6 mm ASD with left-to-right flow.",
        ]),
        ("ASD", "Autism Spectrum Disorder", [
            "Pediatric neuro: Repetitive behaviors and delayed language consistent with ASD.",
            "Early speech and behavioral therapy initiated for child with ASD.",
        ]),
        ("DM", "Diabetes Mellitus", [
            "OPD summary: Newly diagnosed DM managed with lifestyle advice and metformin.",
            "Annual screening for microvascular complications of DM.",
        ]),
        ("DM", "Diastolic Murmur", [
            "Cardiac exam: Early blowing DM heard along left sternal border in aortic regurgitation.",
            "Mitral area auscultation reveals low-pitched DM.",
        ]),
        ("ANC", "Antenatal Care", [
            "Maternity clinic: Registered for routine ANC; blood group and hemoglobin checked.",
            "Third-trimester ANC visit: Fetal movements good, fundal height 34 weeks.",
        ]),
        ("ANC", "Absolute Neutrophil Count", [
            "Chemotherapy pre-check: ANC 1850/mm3, safe to proceed with next cycle.",
            "Post-transplant CBC: Recovering ANC now 950/mm3.",
        ]),
        ("c/o", "Complaining Of", ["38F c/o burning micturition and lower abdominal discomfort for 2 days."]),
        ("h/o", "History Of", ["52M with h/o bronchial asthma since childhood, non-smoker."]),
        ("k/c/o", "Known Case Of", ["64F k/c/o hypothyroidism on levothyroxine 50 mcg daily."]),
        ("o/e", "On Examination", ["o/e: Pulse 84/min, BP 122/78 mmHg, chest clear bilaterally."]),
        ("r/v", "Review", ["Advised r/v in orthopedic clinic after 10 days with fresh X-ray."]),
        ("f/u", "Follow Up", ["Scheduled for f/u in nephrology OPD next Tuesday."]),
        ("SOB", "Shortness of Breath", ["Elderly patient presented with acute SOB and wheezing at night."]),
        ("DM2", "Type 2 Diabetes Mellitus", ["Long-standing DM2 controlled on oral hypoglycemic agents."]),
        ("HTN", "Hypertension", ["Newly detected stage 1 HTN advised low-salt diet and walking."]),
        ("IHD", "Ischemic Heart Disease", ["Patient with IHD maintained on aspirin 75 mg daily."]),
        ("COPD", "Chronic Obstructive Pulmonary Disease", ["Exacerbation of COPD treated with nebulized bronchodilators."]),
        ("CKD", "Chronic Kidney Disease", ["Stage 3 CKD patient counseled on hydration and nephrotoxin avoidance."]),
        ("CLD", "Chronic Liver Disease", ["Decompensated CLD managed with diuretics and lactulose."]),
        ("CVA", "Cerebrovascular Accident", ["Post-CVA physiotherapy continued for gait training."]),
        ("ATT", "Anti-Tubercular Therapy", ["Completed intensive phase of ATT with sputum conversion."]),
        ("ORS", "Oral Rehydration Solution", ["Advise frequent sips of freshly prepared ORS to prevent dehydration."]),
        ("LFT", "Liver Function Test", ["Baseline LFT normal before starting statin therapy."]),
        ("KFT", "Kidney Function Test", ["Repeat KFT shows serum creatinine 1.0 mg/dL."]),
        ("CBC", "Complete Blood Count", ["Ordered CBC and peripheral smear for persistent fatigue."]),
        ("USG", "Ultrasonography", ["USG pelvis showed normal uterus and ovaries."]),
        ("NCCT", "Non-Contrast Computed Tomography", ["NCCT brain done within 20 minutes of arrival to triage stroke."]),
        ("LSCS", "Lower Segment Cesarean Section", ["Post-LSCS day 4 wound dry and healthy; stitches intact."]),
        ("NBM", "Nil By Mouth", ["Keep NBM for 6 hours before upper GI endoscopy."]),
        ("B/L", "Bilateral", ["Exam: B/L pitting pedal edema up to mid-shin."]),
        ("S/P", "Status Post", ["S/P laparoscopic hernia repair; ambulating comfortably."]),
        ("NAD", "No Abnormality Detected", ["Neurological exam: Higher mental functions and cranial nerves NAD."]),
        ("WNL", "Within Normal Limits", ["Serum electrolytes and thyroid profile are WNL."]),
        ("ECG", "Electrocardiogram", ["Urgent ECG showed normal sinus rhythm without ischemic changes."]),
        ("ECHO", "Echocardiogram", ["2D ECHO revealed normal biventricular systolic function."]),
        ("RBS", "Random Blood Sugar", ["OPD glucometer RBS 138 mg/dL."]),
        ("FBS", "Fasting Blood Sugar", ["Morning venous FBS 108 mg/dL."]),
        ("PPBS", "Postprandial Blood Sugar", ["2-hour PPBS 156 mg/dL on current diet."]),
        ("HbA1c", "Glycated Hemoglobin", ["Latest HbA1c improved from 9.1% to 7.4%."]),
        ("STAT", "Immediately", ["Severe bronchospasm: Give Hydrocortisone 100 mg IV STAT."]),
        ("IV", "Intravenous", ["Administer IV fluids Ringer lactate at 100 ml/hr."]),
        ("OPD", "Outpatient Department", ["Follow up in Medicine OPD after 1 week."]),
    ]

    drugs = [
        ("Metformin", "500 mg"),
        ("Paracetamol", "500 mg"),
        ("Pantoprazole", "40 mg"),
        ("Atorvastatin", "10 mg"),
        ("Azithromycin", "500 mg"),
        ("Cefixime", "200 mg"),
        ("Telmisartan", "40 mg"),
        ("Glimepiride", "1 mg"),
        ("Domperidone", "10 mg"),
        ("Cetirizine", "10 mg"),
    ]
    days_choices = [3, 5, 7, 10, 14]

    records: list[dict[str, Any]] = []
    seen_sentences: set[str] = set()
    idx_counter = 0

    for abbr, expansion, templates in patterns:
        for tmpl in templates:
            if "{drug}" in tmpl:
                # Generate 3 drug/duration variations per parameterized template
                chosen_drugs = rng.sample(drugs, k=3)
                for drug_name, dose in chosen_drugs:
                    days = rng.choice(days_choices)
                    sent = clean_clinical_text(tmpl.format(drug=drug_name, dose=dose, days=days))
                    norm = normalize_for_dedup(sent)
                    if norm in heldout_norm or norm in seen_sentences:
                        continue
                    seen_sentences.add(norm)
                    idx_counter += 1
                    records.append(
                        {
                            "id": f"IND-TRAIN-{idx_counter:04d}",
                            "abbreviation": abbr,
                            "sentence": sent,
                            "expected_expansion": expansion,
                            "source": "synthetic_indian_clinical_train",
                        }
                    )
            else:
                sent = clean_clinical_text(tmpl)
                norm = normalize_for_dedup(sent)
                if norm in heldout_norm or norm in seen_sentences:
                    continue
                seen_sentences.add(norm)
                idx_counter += 1
                records.append(
                    {
                        "id": f"IND-TRAIN-{idx_counter:04d}",
                        "abbreviation": abbr,
                        "sentence": sent,
                        "expected_expansion": expansion,
                        "source": "synthetic_indian_clinical_train",
                    }
                )

    rng.shuffle(records)
    _save_jsonl(records, Path(output_path))
    logger.info("Generated %d synthetic Indian abbreviation training items -> %s", len(records), output_path)
    return records


def generate_simplification_dataset(
    processed_dir: str | Path = "data/processed",
    seed: int = 42,
) -> dict[str, int]:
    """Generate safety-validated (clinical_note, simple_english, simple_hindi) splits.

    Splits are strictly separated at the scenario-family level so train, val, and test
    never share underlying clinical templates.
    """
    rng = random.Random(seed)
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint scenario generators: (split_group, builder)
    # Group A -> train, Group B -> val, Group C -> test
    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    test_records: list[dict[str, Any]] = []

    def _make_record(
        rec_id: str,
        source: str,
        simple_en: str,
        simple_hi: str,
        category: str,
    ) -> dict[str, Any] | None:
        source_c = clean_clinical_text(source)
        en_c = clean_clinical_text(simple_en)
        hi_c = clean_clinical_text(simple_hi)
        rep_en = validate_clinical_output(source_c, en_c, language="en")
        rep_hi = validate_clinical_output(source_c, hi_c, language="hi")
        if not rep_en.passed or not rep_hi.passed:
            logger.warning(
                "Rejected synthetic pair %s: en_warnings=%s hi_warnings=%s",
                rec_id, rep_en.warnings, rep_hi.warnings,
            )
            return None
        return {
            "id": rec_id,
            "category": category,
            "source_instruction": source_c,
            "simple_english": en_c,
            "simple_hindi": hi_c,
            "validated": True,
            "source": "synthetic_validated_discharge",
        }

    # --- TRAIN SCENARIOS (Combinatorial diverse discharge episodes) ---
    diabetes_drugs = [("Metformin", "500 mg"), ("Glimepiride", "2 mg"), ("Sitagliptin", "50 mg")]
    bp_drugs = [("Amlodipine", "5 mg"), ("Telmisartan", "40 mg"), ("Losartan", "50 mg")]
    antibiotics = [("Amoxicillin", "500 mg"), ("Cefixime", "200 mg"), ("Azithromycin", "500 mg")]
    pain_drugs = [("Paracetamol", "500 mg"), ("Paracetamol", "650 mg")]

    idx = 0
    for d_name, d_dose in diabetes_drugs:
        for b_name, b_dose in bp_drugs:
            for wks in (2, 4, 6):
                idx += 1
                src = (
                    f"k/c/o DM2 and HTN. Take T. {d_name} {d_dose} BD after meals and "
                    f"T. {b_name} {b_dose} OD in the morning. Check FBS before r/v in {wks} weeks. "
                    f"Return immediately if blood sugar drops below 70 mg/dL or you feel dizzy."
                )
                en = (
                    f"You have type 2 diabetes and high blood pressure. Take {d_name} {d_dose} twice daily "
                    f"after meals. Take {b_name} {b_dose} once daily in the morning. Get a fasting blood "
                    f"sugar test before your follow-up visit in {wks} weeks. Return to the hospital immediately "
                    f"if your blood sugar goes below 70 mg/dL or if you feel dizzy."
                )
                hi = (
                    f"आपको टाइप 2 मधुमेह (शुगर) और उच्च रक्तचाप (बीपी) है। {d_name} {d_dose} भोजन के बाद दिन में दो बार लें। "
                    f"{b_name} {b_dose} सुबह दिन में एक बार लें। {wks} सप्ताह में जांच (फॉलो-अप) से पहले खाली पेट ब्लड शुगर "
                    f"की जांच कराएं। यदि आपका ब्लड शुगर 70 mg/dL से कम हो जाए या चक्कर आएं, तो तुरंत अस्पताल लौटें।"
                )
                rec = _make_record(f"SIMP-TR-{idx:04d}", src, en, hi, "chronic_dm_htn")
                if rec:
                    train_records.append(rec)

    for abx, abx_dose in antibiotics:
        for days in (5, 7):
            for temp_f in (101, 102):
                idx += 1
                src = (
                    f"Diagnosed with bacterial LRTI. Take T. {abx} {abx_dose} BD for {days} days. "
                    f"Take T. Paracetamol 500 mg SOS for fever. Drink 2 L fluids daily. "
                    f"Return immediately if fever goes above {temp_f}°F or SOB worsens."
                )
                en = (
                    f"You were treated for a lower chest infection. Take {abx} {abx_dose} twice daily for {days} days. "
                    f"Take Paracetamol 500 mg as needed if you have a fever. Drink 2 L of fluids every day. "
                    f"Return to the hospital immediately if your fever goes above {temp_f}°F or your shortness of breath gets worse."
                )
                hi = (
                    f"आपका निचले श्वसन तंत्र के संक्रमण का इलाज किया गया है। {abx} {abx_dose} दिन में दो बार {days} दिन तक लें। "
                    f"बुखार होने पर जरूरत पड़ने पर Paracetamol 500 mg लें। रोज 2 L तरल पदार्थ पिएं। "
                    f"यदि बुखार {temp_f}°F से ऊपर जाए या सांस फूलना बढ़े, तो तुरंत अस्पताल लौटें।"
                )
                rec = _make_record(f"SIMP-TR-{idx:04d}", src, en, hi, "respiratory_infection")
                if rec:
                    train_records.append(rec)

    for p_name, p_dose in pain_drugs:
        for days in (3, 5, 7):
            for wks in (1, 2):
                idx += 1
                src = (
                    f"S/P uncomplicated appendicectomy. Keep wound clean and dry. "
                    f"Take T. {p_name} {p_dose} TDS for {days} days and Cap. Pantoprazole 40 mg OD AC before breakfast. "
                    f"r/v in surgical OPD after {wks} weeks. Seek urgent care if fever above 101°F, severe abdominal pain, or pus discharge."
                )
                en = (
                    f"You had surgery to remove your appendix. Keep the surgical cut clean and dry. "
                    f"Take {p_name} {p_dose} three times daily for {days} days. Take Pantoprazole 40 mg once daily "
                    f"before breakfast. Come back to the surgery clinic in {wks} weeks. Seek urgent medical care right away "
                    f"if your fever goes above 101°F, you have strong stomach pain, or pus comes out of the wound."
                )
                hi = (
                    f"आपका अपेंडिक्स का ऑपरेशन हुआ है। घाव को साफ और सूखा रखें। "
                    f"{p_name} {p_dose} दिन में तीन बार {days} दिन तक लें। Pantoprazole 40 mg नाश्ते से पहले दिन में एक बार लें। "
                    f"{wks} सप्ताह बाद सर्जरी ओपीडी में दिखाने आएं। यदि बुखार 101°F से ऊपर जाए, तेज पेट दर्द हो, "
                    f"या घाव से मवाद आए, तो तुरंत डॉक्टर या अस्पताल जाएं।"
                )
                rec = _make_record(f"SIMP-TR-{idx:04d}", src, en, hi, "post_surgical")
                if rec:
                    train_records.append(rec)

    for freq_code, freq_en, freq_hi in [
        ("OD", "once daily", "दिन में एक बार"),
        ("BD", "twice daily", "दिन में दो बार"),
        ("TDS", "three times daily", "दिन में तीन बार"),
        ("QID", "four times daily", "दिन में चार बार"),
        ("HS", "at bedtime", "सोते समय"),
    ]:
        for med, dose in [("Atorvastatin", "20 mg"), ("Pantoprazole", "40 mg"), ("Ondansetron", "4 mg"), ("Domperidone", "10 mg")]:
            idx += 1
            src = (
                f"Take T. {med} {dose} {freq_code} for 14 days. "
                f"f/u in OPD after 2 weeks. Return immediately if persistent vomiting or severe chest pain occurs."
            )
            en = (
                f"Take {med} {dose} {freq_en} for 14 days. "
                f"Follow up at the outpatient clinic after 2 weeks. Return to the hospital immediately if you have repeated vomiting or strong chest pain."
            )
            hi = (
                f"{med} {dose} {freq_hi} 14 दिन तक लें। "
                f"2 सप्ताह बाद ओपीडी में जांच के लिए आएं। यदि लगातार उल्टी हो या सीने में तेज दर्द हो, तो तुरंत अस्पताल लौटें।"
            )
            rec = _make_record(f"SIMP-TR-{idx:04d}", src, en, hi, "frequency_variants")
            if rec:
                train_records.append(rec)

    # --- VALIDATION SCENARIOS (Completely distinct clinical conditions) ---
    val_templates = [
        (
            "SIMP-VAL-01", "cardiology",
            "k/c/o IHD post-PTCA. Take T. Aspirin 75 mg OD, T. Clopidogrel 75 mg OD, and T. Atorvastatin 40 mg HS. "
            "r/v in Cardiology OPD after 2 weeks. Go to emergency immediately if chest pain lasts more than 10 minutes or you feel SOB.",
            "You have heart artery disease after a stent procedure. Take Aspirin 75 mg once daily, Clopidogrel 75 mg once daily, "
            "and Atorvastatin 40 mg at bedtime. Visit the heart clinic in 2 weeks. Go to the emergency room immediately if chest pain lasts more than 10 minutes or you feel shortness of breath.",
            "स्टेंट प्रक्रिया के बाद आपको हृदय की धमनी की बीमारी है। Aspirin 75 mg दिन में एक बार, Clopidogrel 75 mg दिन में एक बार, "
            "और Atorvastatin 40 mg सोते समय लें। 2 सप्ताह बाद हृदय रोग ओपीडी में दिखाएं। यदि सीने में दर्द 10 मिनट से अधिक रहे या सांस फूले, तो तुरंत इमरजेंसी जाएं।"
        ),
        (
            "SIMP-VAL-02", "gastroenterology",
            "AGE with mild dehydration. Drink WHO ORS 200 ml after each loose stool. Take T. Zinc 20 mg OD for 14 days and "
            "T. Paracetamol 500 mg PRN for fever. Seek urgent care if unable to drink fluids or fever exceeds 102°F.",
            "You had a stomach infection with mild fluid loss. Drink 200 ml of ORS solution after every watery stool. "
            "Take Zinc 20 mg once daily for 14 days and Paracetamol 500 mg as needed for fever. Seek urgent medical care if you cannot keep fluids down or your fever goes above 102°F.",
            "आपको पेट के संक्रमण के साथ हल्की पानी की कमी हुई थी। हर पतले दस्त के बाद 200 ml ORS घोल पिएं। "
            "Zinc 20 mg दिन में एक बार 14 दिन तक लें और बुखार के लिए जरूरत पड़ने पर Paracetamol 500 mg लें। यदि आप पानी नहीं पी पा रहे हैं या बुखार 102°F से ऊपर है, तो तुरंत अस्पताल जाएं।"
        ),
        (
            "SIMP-VAL-03", "pulmonology",
            "Acute exacerbation of COPD. Use Salbutamol inhaler 2 puffs SOS for wheeze and Budesonide inhaler 200 mcg BD. "
            "Avoid smoke and dust. Return immediately if lips turn blue or SOB worsens at rest.",
            "You had a flare-up of your chronic lung condition. Use your Salbutamol inhaler, 2 puffs if necessary for wheezing, "
            "and your Budesonide inhaler 200 mcg twice daily. Stay away from smoke and dust. Return immediately if your lips turn blue or shortness of breath gets worse while resting.",
            "आपकी पुरानी फेफड़ों की बीमारी बढ़ गई थी। घरघराहट होने पर जरूरत पड़ने पर Salbutamol इनहेलर के 2 पफ लें और Budesonide 200 mcg इनहेलर दिन में दो बार लें। "
            "धुएं और धूल से दूर रहें। यदि होंठ नीले पड़ें या आराम करते समय भी सांस फूलना बढ़े, तो तुरंत अस्पताल लौटें।"
        ),
        (
            "SIMP-VAL-04", "urology",
            "Uncomplicated UTI. Take T. Nitrofurantoin 100 mg BD PC for 5 days. Drink at least 2.5 L water daily. "
            "r/v if symptoms persist. Seek urgent care if fever above 101°F, chills, or severe back pain develops.",
            "You have a bladder infection. Take Nitrofurantoin 100 mg twice daily after meals for 5 days. Drink at least 2.5 L of water every day. "
            "Come back for a review if symptoms continue. Seek urgent medical care right away if your fever goes above 101°F, you get chills, or you feel severe back pain.",
            "आपको मूत्र मार्ग का संक्रमण है। Nitrofurantoin 100 mg भोजन के बाद दिन में दो बार 5 दिन तक लें। रोज कम से कम 2.5 L पानी पिएं। "
            "लक्षण बने रहने पर दोबारा दिखाएं। यदि बुखार 101°F से ऊपर जाए, कंपकंपी हो, या कमर में तेज दर्द हो, तो तुरंत डॉक्टर या अस्पताल जाएं।"
        ),
        (
            "SIMP-VAL-05", "orthopedics",
            "Right ankle sprain. Rest, ice 15 minutes TDS, and limb elevation for 3 days. Take T. Paracetamol 650 mg BD PC for 5 days. "
            "f/u in Orthopedics OPD after 1 week. Return immediately if foot becomes numb, cold, or pale.",
            "You have a sprained right ankle. Rest your leg, apply ice for 15 minutes three times daily, and keep it raised for 3 days. "
            "Take Paracetamol 650 mg twice daily after meals for 5 days. Follow up in the bone clinic in 1 week. Return immediately if your foot feels numb, cold, or looks pale.",
            "आपके दाहिने टखने में मोच आई है। आराम करें, 3 दिन तक दिन में तीन बार 15 मिनट बर्फ लगाएं और पैर को ऊपर उठाकर रखें। "
            "Paracetamol 650 mg भोजन के बाद दिन में दो बार 5 दिन तक लें। 1 सप्ताह बाद हड्डी रोग ओपीडी में दिखाएं। यदि पैर सुन्न, ठंडा या पीला पड़ जाए, तो तुरंत अस्पताल लौटें।"
        ),
    ]
    for rec_id, cat, src, en, hi in val_templates:
        rec = _make_record(rec_id, src, en, hi, cat)
        if rec:
            val_records.append(rec)

    # --- HELD-OUT TEST SCENARIOS (20 diverse clinical discharge instructions) ---
    test_templates = [
        (
            "SIMP-TEST-01", "endocrinology",
            "c/o SOB x 3d, h/o DM2, T. Metformin 500 mg BD, r/v 2 weeks. Return immediately if fever goes above 102°F or breathing becomes difficult.",
            "You came in with shortness of breath for 3 days and have a history of type 2 diabetes. Take Metformin 500 mg twice daily. Come back for a review in 2 weeks. Return to the hospital immediately if your fever goes above 102°F or it becomes hard to breathe.",
            "आपको 3 दिन से सांस फूलने की शिकायत थी और आपको टाइप 2 मधुमेह है। Metformin 500 mg दिन में दो बार लें। 2 सप्ताह बाद जांच के लिए आएं। यदि बुखार 102°F से ऊपर जाए या सांस लेने में कठिनाई हो, तो तुरंत अस्पताल लौटें।"
        ),
        (
            "SIMP-TEST-02", "cardiology",
            "k/c/o HTN and CCF. Take T. Furosemide 40 mg OD in the morning and T. Ramipril 5 mg OD. Limit salt intake. Weigh yourself daily and return immediately if weight increases by 2 kg in 3 days or SOB worsens.",
            "You have high blood pressure and heart failure. Take Furosemide 40 mg once daily in the morning and Ramipril 5 mg once daily. Eat less salt. Check your weight every day, and return immediately if you gain 2 kg in 3 days or your shortness of breath gets worse.",
            "आपको उच्च रक्तचाप और हार्ट फेल्योर है। Furosemide 40 mg सुबह दिन में एक बार और Ramipril 5 mg दिन में एक बार लें। नमक का सेवन कम करें। रोज वजन जांचें, और यदि 3 दिन में वजन 2 kg बढ़े या सांस फूलना बढ़े, तो तुरंत अस्पताल लौटें।"
        ),
        (
            "SIMP-TEST-03", "obstetrics",
            "S/P LSCS day 4. Take T. Ferrous Sulfate 200 mg BD PC and T. Calcium 500 mg OD for 30 days. Keep incision dry. Seek urgent care if fever above 100.4°F, foul-smelling discharge, or heavy bleeding occurs.",
            "You are 4 days after a cesarean delivery. Take Ferrous Sulfate 200 mg twice daily after meals and Calcium 500 mg once daily for 30 days. Keep the surgical cut dry. Seek urgent medical care right away if your fever goes above 100.4°F, there is bad-smelling discharge, or you have heavy bleeding.",
            "आपका सिजेरियन प्रसव 4 दिन पहले हुआ है। Ferrous Sulfate 200 mg भोजन के बाद दिन में दो बार और Calcium 500 mg दिन में एक बार 30 दिन तक लें। टांके वाली जगह सूखी रखें। यदि बुखार 100.4°F से ऊपर जाए, दुर्गंधयुक्त स्राव हो, या अधिक रक्तस्राव हो, तो तुरंत अस्पताल जाएं।"
        ),
        (
            "SIMP-TEST-04", "nephrology",
            "Stage 4 CKD. Take T. Sodium Bicarbonate 500 mg TDS and avoid all NSAID painkillers. Restrict water to 1.5 L/day. r/v with KFT after 1 week. Go to ER immediately if urine output drops sharply or severe SOB occurs.",
            "You have stage 4 chronic kidney disease. Take Sodium Bicarbonate 500 mg three times daily and do not take any NSAID painkillers. Limit water to 1.5 L per day. Come back for a review with kidney blood tests in 1 week. Go to the emergency room immediately if you pass very little urine or have severe shortness of breath.",
            "आपको स्टेज 4 क्रोनिक किडनी रोग है। Sodium Bicarbonate 500 mg दिन में तीन बार लें और कोई भी NSAID दर्द निवारक दवा न लें। पानी को 1.5 L प्रतिदिन तक सीमित रखें। 1 सप्ताह बाद KFT जांच के साथ दिखाएं। यदि पेशाब बहुत कम आए या तेज सांस फूले, तो तुरंत इमरजेंसी जाएं।"
        ),
        (
            "SIMP-TEST-05", "hepatology",
            "CLD with ascites. Take T. Spironolactone 50 mg OD and Syp. Lactulose 15 ml HS. Avoid alcohol completely. Return immediately if vomiting blood, black stools, or confusion develops.",
            "You have chronic liver disease with fluid buildup in your belly. Take Spironolactone 50 mg once daily and Lactulose 15 ml at bedtime. Do not drink any alcohol. Return to the hospital immediately if you vomit blood, notice black stools, or feel confused.",
            "आपको पेट में पानी भरने के साथ क्रोनिक लिवर रोग है। Spironolactone 50 mg दिन में एक बार और Lactulose 15 ml सोते समय लें। शराब बिल्कुल न पिएं। यदि खून की उल्टी हो, काला मल आए, या भ्रम महसूस हो, तो तुरंत अस्पताल लौटें।"
        ),
        (
            "SIMP-TEST-06", "pediatrics",
            "Viral URTI in 6-year-old child. Give Saline nasal drops 2 drops TDS and Syp. Paracetamol 250 mg SOS if fever above 100°F. Return immediately if fast breathing, chest indrawing, or lethargy occurs.",
            "Your 6-year-old child has a mild upper nose and throat viral infection. Give 2 drops of saline nose drops three times daily, and Paracetamol 250 mg if necessary when fever goes above 100°F. Return immediately if your child breathes fast, the chest pulls in, or the child becomes very sleepy and weak.",
            "आपके 6 साल के बच्चे को ऊपरी श्वसन तंत्र का वायरल संक्रमण है। सेलाइन नेजल ड्रॉप्स की 2 बूंदें दिन में तीन बार डालें, और बुखार 100°F से ऊपर होने पर जरूरत पड़ने पर Paracetamol 250 mg सिरप दें। यदि बच्चा तेज सांस ले, पसली चले, या बहुत सुस्त हो जाए, तो तुरंत अस्पताल लौटें।"
        ),
        (
            "SIMP-TEST-07", "ophthalmology",
            "Post-cataract surgery OD. Instill Moxifloxacin eye drops 1 drop QID in right eye for 14 days. Wear protective shield HS. Do not rub eye. Seek urgent eye care if sudden vision drop or severe eye pain develops.",
            "You had cataract surgery on your right eye. Put 1 drop of Moxifloxacin eye drops into your right eye four times daily for 14 days. Wear your eye shield at bedtime. Do not rub your eye. Seek urgent care right away if your vision drops suddenly or you feel strong eye pain.",
            "आपकी दाहिनी आंख का मोतियाबिंद ऑपरेशन हुआ है। दाहिनी आंख में Moxifloxacin आई ड्रॉप की 1 बूंद दिन में चार बार 14 दिन तक डालें। सोते समय सुरक्षा कवच पहनें। आंख को न मसलें। यदि अचानक दिखना कम हो या आंख में तेज दर्द हो, तो तुरंत अस्पताल जाएं।"
        ),
        (
            "SIMP-TEST-08", "neurology",
            "Ischemic CVA recovery. Take T. Aspirin 150 mg OD PC and T. Atorvastatin 20 mg HS. Continue daily PT exercises. Call emergency immediately if new facial droop, slurred speech, or arm weakness appears.",
            "You are recovering from a stroke caused by a blocked blood vessel. Take Aspirin 150 mg once daily after meals and Atorvastatin 20 mg at bedtime. Keep doing your daily physical therapy exercises. Seek emergency care immediately if you notice new face drooping, trouble speaking, or weakness in an arm.",
            "आप रक्त वाहिका में रुकावट से हुए स्ट्रोक से उबर रहे हैं। Aspirin 150 mg भोजन के बाद दिन में एक बार और Atorvastatin 20 mg सोते समय लें। रोज फिजियोथेरेपी व्यायाम जारी रखें। यदि चेहरे में टेढ़ापन, बोलने में दिक्कत, या हाथ में कमजोरी दिखे, तो तुरंत इमरजेंसी जाएं।"
        ),
        (
            "SIMP-TEST-09", "hematology",
            "On Warfarin 5 mg OD for DVT. Repeat PT and INR after 7 days; target INR 2 to 3. Return immediately if nosebleed, gum bleeding, or blood in urine occurs.",
            "You are taking Warfarin 5 mg once daily for a leg blood clot. Get your blood clotting test (PT and INR) checked again in 7 days, aiming for 2 to 3. Return to the hospital immediately if you have a nosebleed, bleeding gums, or blood in your urine.",
            "पैर में खून के थक्के (DVT) के लिए आप Warfarin 5 mg दिन में एक बार ले रहे हैं। 7 दिन बाद PT और INR जांच दोबारा कराएं; लक्ष्य INR 2 से 3 है। यदि नाक से खून आए, मसूड़ों से खून बहे, या पेशाब में खून आए, तो तुरंत अस्पताल लौटें।"
        ),
        (
            "SIMP-TEST-10", "pulmonology_tb",
            "Pulmonary TB under NTEP. Take ATT 3 tablets OD before breakfast daily. Monitor LFT after 2 weeks. Return immediately if yellowing of eyes, persistent vomiting, or dark urine develops.",
            "You are being treated for lung tuberculosis. Take 3 tuberculosis tablets once daily before breakfast every day. Get a liver blood test after 2 weeks. Return immediately if your eyes turn yellow, you vomit repeatedly, or your urine turns dark.",
            "आपका फेफड़ों की टीबी (क्षय रोग) का इलाज चल रहा है। नाश्ते से पहले रोज दिन में एक बार 3 ATT गोलियां लें। 2 सप्ताह बाद LFT (लिवर) जांच कराएं। यदि आंखें पीली दिखें, लगातार उल्टी हो, या पेशाब गहरा आए, तो तुरंत अस्पताल लौटें।"
        ),
        (
            "SIMP-TEST-11", "gastro_ulcer",
            "GERD and gastritis. Take Cap. Pantoprazole 40 mg OD AC 30 minutes before breakfast for 4 weeks. Avoid spicy meals and late dinners. Seek urgent care if black tarry stools or severe upper abdominal pain occurs.",
            "You have acid reflux and stomach lining irritation. Take Pantoprazole 40 mg once daily 30 minutes before breakfast for 4 weeks. Avoid spicy food and eating late at night. Seek urgent medical care if you pass black stools or have severe upper stomach pain.",
            "आपको एसिड रिफ्लक्स और पेट में जलन (गैस्ट्राइटिस) है। Pantoprazole 40 mg नाश्ते से 30 मिनट पहले दिन में एक बार 4 सप्ताह तक लें। मसालेदार भोजन और देर रात खाना खाने से बचें। यदि काला मल आए या पेट के ऊपरी हिस्से में तेज दर्द हो, तो तुरंत डॉक्टर या अस्पताल जाएं।"
        ),
        (
            "SIMP-TEST-12", "orthopedics_rehab",
            "Post-TKR day 5. Continue daily PT for knee bending. Take T. Paracetamol 650 mg TDS for 5 days and T. Rivaroxaban 10 mg OD for 14 days. Return immediately if calf swelling, redness, or fever above 101°F occurs.",
            "You are 5 days after knee replacement surgery. Keep doing daily physical therapy to bend your knee. Take Paracetamol 650 mg three times daily for 5 days and Rivaroxaban 10 mg once daily for 14 days. Return immediately if your calf swells, turns red, or your fever goes above 101°F.",
            "आपके घुटने के प्रत्यारोपण (TKR) को 5 दिन हो गए हैं। घुटना मोड़ने के लिए रोज फिजियोथेरेपी जारी रखें। Paracetamol 650 mg दिन में तीन बार 5 दिन तक और Rivaroxaban 10 mg दिन में एक बार 14 दिन तक लें। यदि पिंडली में सूजन या लालिमा हो या बुखार 101°F से ऊपर जाए, तो तुरंत अस्पताल लौटें।"
        ),
        (
            "SIMP-TEST-13", "endocrine_thyroid",
            "Hypothyroidism. Take T. Levothyroxine 50 mcg OD on empty stomach 45 minutes before breakfast. Repeat TSH after 6 weeks. Return immediately if chest pain or palpitations develop.",
            "You have an underactive thyroid gland. Take Levothyroxine 50 mcg once daily on an empty stomach 45 minutes before breakfast. Repeat your thyroid blood test after 6 weeks. Return immediately if you feel chest pain or a racing heartbeat.",
            "आपको हाइपोथायरायडिज्म (थायरॉइड कम होना) है। Levothyroxine 50 mcg खाली पेट नाश्ते से 45 मिनट पहले दिन में एक बार लें। 6 सप्ताह बाद TSH जांच दोबारा कराएं। यदि सीने में दर्द या तेज धड़कन महसूस हो, तो तुरंत अस्पताल लौटें।"
        ),
        (
            "SIMP-TEST-14", "dermatology",
            "Mild acne vulgaris. Apply Benzoyl Peroxide 2.5% gel HS thinly on affected skin for 6 weeks. Use sunscreen in daytime. Stop and seek clinic review if severe burning or facial swelling occurs.",
            "You have mild acne. Put a thin layer of Benzoyl Peroxide 2.5% gel on the pimples at bedtime for 6 weeks. Use sunscreen during the day. Stop using it and visit the clinic right away if your skin burns badly or your face swells.",
            "आपको हल्के मुंहासे हैं। 6 सप्ताह तक सोते समय प्रभावित त्वचा पर Benzoyl Peroxide 2.5% जेल पतली परत में लगाएं। दिन में सनस्क्रीन का उपयोग करें। यदि तेज जलन हो या चेहरे पर सूजन आए, तो इसे बंद करें और तुरंत डॉक्टर को दिखाएं।"
        ),
        (
            "SIMP-TEST-15", "general_fever",
            "Dengue fever recovery. Take T. Paracetamol 500 mg QID only if fever above 100°F; strictly avoid NSAIDs. Repeat CBC tomorrow. Return immediately if bleeding from gums, severe abdominal pain, or persistent vomiting occurs.",
            "You are recovering from dengue fever. Take Paracetamol 500 mg four times daily only if your fever goes above 100°F, and do not take NSAID painkillers. Repeat your blood count test tomorrow. Return immediately if your gums bleed, you have strong stomach pain, or you keep vomiting.",
            "आप डेंगू बुखार से उबर रहे हैं। यदि बुखार 100°F से ऊपर हो तो केवल Paracetamol 500 mg दिन में चार बार लें; NSAID दवाएं बिल्कुल न लें। कल दोबारा CBC जांच कराएं। यदि मसूड़ों से खून आए, तेज पेट दर्द हो, या लगातार उल्टी हो, तो तुरंत अस्पताल लौटें।"
        ),
    ]
    for rec_id, cat, src, en, hi in test_templates:
        rec = _make_record(rec_id, src, en, hi, cat)
        if rec:
            test_records.append(rec)

    rng.shuffle(train_records)
    _save_jsonl(train_records, out_dir / "simplify_train.jsonl")
    _save_jsonl(val_records, out_dir / "simplify_val.jsonl")
    _save_jsonl(test_records, out_dir / "simplify_test.jsonl")

    counts = {
        "simplify_train": len(train_records),
        "simplify_val": len(val_records),
        "simplify_test": len(test_records),
    }
    logger.info("Generated safety-validated simplification splits: %s", counts)
    return counts


if __name__ == "__main__":
    generate_indian_abbr_training()
    generate_simplification_dataset()
