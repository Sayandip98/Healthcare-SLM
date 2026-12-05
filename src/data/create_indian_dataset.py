"""Create and validate the 100-item independent Indian clinical abbreviation test set.

All entries are synthetically authored clinical/discharge sentences grounded in
publicly published Indian clinical conventions (MoHFW Standard Treatment Guidelines,
ICMR guidelines, WHO terminology, RxNorm, and ICD-10). Zero real patient data is used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)

# 100 curated, non-overlapping Indian clinical abbreviation items.
# Each tuple: (id, category, abbreviation, sentence, candidates, expected_expansion, annotation_note)
_RAW_ITEMS: list[tuple[str, str, str, str, list[str], str, str]] = [
    # --- 1-16: Indian Dosing Shorthand (OD, BD, TDS, QID, HS, SOS, PRN, STAT, AC, PC) + Ambiguity ---
    (
        "IND-001", "dosing_shorthand", "OD",
        "k/c/o HTN, start T. Amlodipine 5 mg OD after breakfast and monitor BP daily.",
        ["Once Daily", "Right Eye (Oculus Dexter)", "Overdose"],
        "Once Daily",
        "Prescription frequency context ('5 mg OD after breakfast') per MoHFW STG / RxNorm.",
    ),
    (
        "IND-002", "ambiguous_clinical", "OD",
        "Ophthalmology OPD note: Blurred vision in OD with early nuclear cataract; advised slit lamp review.",
        ["Right Eye (Oculus Dexter)", "Once Daily", "Overdose"],
        "Right Eye (Oculus Dexter)",
        "Ophthalmology anatomical context ('vision in OD') per ICD-10 / WHO eye terminology.",
    ),
    (
        "IND-003", "ambiguous_clinical", "OD",
        "Emergency note: Young adult brought with suspected sedative OD; airway patent, GCS 13/15.",
        ["Overdose", "Once Daily", "Right Eye (Oculus Dexter)"],
        "Overdose",
        "Toxicology/emergency context ('suspected sedative OD') per WHO clinical coding.",
    ),
    (
        "IND-004", "dosing_shorthand", "BD",
        "c/o polyuria, newly detected DM2: T. Metformin 500 mg BD with meals, review after 2 weeks.",
        ["Twice Daily", "Bile Duct", "Brain Death"],
        "Twice Daily",
        "Latin 'bis in die' dosing shorthand standard in Indian prescriptions (MoHFW STG).",
    ),
    (
        "IND-005", "dosing_shorthand", "BD",
        "Discharge advice: Tab. Amoxicillin-Clavulanate 625 mg BD for 5 days post dental extraction.",
        ["Twice Daily", "Bile Duct", "Behcet Disease"],
        "Twice Daily",
        "Antibiotic regimen dosing context ('625 mg BD for 5 days') per ICMR antimicrobial guidelines.",
    ),
    (
        "IND-006", "dosing_shorthand", "TDS",
        "Viral pharyngitis: Warm saline gargles TDS and Tab. Paracetamol 500 mg if febrile.",
        ["Three Times Daily", "Total Dissolved Solids", "Transdermal System"],
        "Three Times Daily",
        "Latin 'ter die sumendum' standard Indian prescription frequency (MoHFW STG).",
    ),
    (
        "IND-007", "dosing_shorthand", "TDS",
        "AGE with mild dehydration: Continue ORS sips and Tab. Zinc 20 mg once daily; Domperidone 10 mg TDS before food.",
        ["Three Times Daily", "Total Dissolved Solids", "Transvaginal Sonography"],
        "Three Times Daily",
        "Antiemetic dosing schedule ('10 mg TDS before food') per Indian outpatient practice.",
    ),
    (
        "IND-008", "dosing_shorthand", "QID",
        "Acute bacterial conjunctivitis: Instill Moxifloxacin 0.5% eye drops QID in left eye for 7 days.",
        ["Four Times Daily", "Once Daily", "Twice Daily"],
        "Four Times Daily",
        "Latin 'quater in die' ophthalmic drop frequency per MoHFW ophthalmology STG.",
    ),
    (
        "IND-009", "dosing_shorthand", "QID",
        "Post-op pain protocol: Oral rinses with chlorhexidine solution QID after meals.",
        ["Four Times Daily", "Three Times Daily", "At Bedtime"],
        "Four Times Daily",
        "Four-times-daily rinse instruction ('QID after meals').",
    ),
    (
        "IND-010", "dosing_shorthand", "HS",
        "Dyslipidemia follow-up: Tab. Atorvastatin 20 mg HS, repeat fasting lipid profile in 3 months.",
        ["At Bedtime", "Heart Sounds", "Hidradenitis Suppurativa"],
        "At Bedtime",
        "Latin 'hora somni' dosing shorthand standard for statins in India (MoHFW/ICMR).",
    ),
    (
        "IND-011", "ambiguous_clinical", "HS",
        "CVS examination: S1 S2 heard, normal HS, no murmur or pericardial rub auscultated.",
        ["Heart Sounds", "At Bedtime", "Hepatosplenomegaly"],
        "Heart Sounds",
        "Cardiovascular physical exam context ('S1 S2 heard, normal HS').",
    ),
    (
        "IND-012", "dosing_shorthand", "SOS",
        "Post-laparoscopic cholecystectomy: Tab. Paracetamol 650 mg SOS for fever above 100 F or incisional pain.",
        ["If Necessary", "Twice Daily", "At Bedtime"],
        "If Necessary",
        "Latin 'si opus sit' widely used in Indian discharge prescriptions for rescue dosing.",
    ),
    (
        "IND-013", "dosing_shorthand", "SOS",
        "Mild persistent asthma: Budesonide inhaler 2 puffs BD and Salbutamol MDI 2 puffs SOS for wheeze.",
        ["If Necessary", "Once Daily", "Before Meals"],
        "If Necessary",
        "Rescue bronchodilator context ('Salbutamol MDI 2 puffs SOS for wheeze') per GINA/ICMR.",
    ),
    (
        "IND-014", "dosing_shorthand", "PRN",
        "Chronic osteoarthritis knee: Tab. Acetaminophen 500 mg PRN for breakthrough joint pain, max 3 g/day.",
        ["As Needed", "Per Rectum", "Pulse Rate"],
        "As Needed",
        "Latin 'pro re nata' prescription context ('500 mg PRN for breakthrough pain').",
    ),
    (
        "IND-015", "dosing_shorthand", "AC",
        "GERD symptoms: Cap. Pantoprazole 40 mg OD AC 30 minutes before breakfast for 4 weeks.",
        ["Before Meals", "After Meals", "Antecubital"],
        "Before Meals",
        "Latin 'ante cibum' PPI timing instruction ('AC 30 minutes before breakfast').",
    ),
    (
        "IND-016", "dosing_shorthand", "PC",
        "Iron deficiency anemia: Tab. Ferrous Sulfate 200 mg BD PC to reduce gastric irritation.",
        ["After Meals", "Presenting Complaint", "Platelet Count"],
        "After Meals",
        "Latin 'post cibum' dosing instruction ('BD PC to reduce gastric irritation').",
    ),

    # --- 17-48: High-Ambiguity Clinical Abbreviations (Context Disambiguation) ---
    (
        "IND-017", "ambiguous_clinical", "PT",
        "Orthopedic discharge: Total knee replacement uncomplicated; continue daily PT for quadriceps strengthening.",
        ["Physical Therapy", "Prothrombin Time", "Patient"],
        "Physical Therapy",
        "Rehabilitation/orthopedic recovery context ('PT for quadriceps strengthening').",
    ),
    (
        "IND-018", "ambiguous_clinical", "PT",
        "Coagulation workup before liver biopsy: PT is 16.4 seconds with INR 1.38; repeat after vitamin K.",
        ["Prothrombin Time", "Physical Therapy", "Patient"],
        "Prothrombin Time",
        "Coagulation lab context ('PT is 16.4 seconds with INR 1.38').",
    ),
    (
        "IND-019", "ambiguous_clinical", "MS",
        "Cardiology echo: Rheumatic heart disease with severe MS, valve area 0.9 cm2 and LA enlargement.",
        ["Mitral Stenosis", "Multiple Sclerosis", "Magnesium Sulfate"],
        "Mitral Stenosis",
        "Echocardiography/valvular RHD context common in Indian cardiology.",
    ),
    (
        "IND-020", "ambiguous_clinical", "MS",
        "Neurology clinic: Relapsing-remitting MS with optic neuritis and periventricular demyelinating plaques on MRI.",
        ["Multiple Sclerosis", "Mitral Stenosis", "Morphine Sulfate"],
        "Multiple Sclerosis",
        "Neurology demyelination context ('optic neuritis and periventricular plaques').",
    ),
    (
        "IND-021", "ambiguous_clinical", "MS",
        "Obstetric ICU: Severe pre-eclampsia with hyperreflexia; Pritchard regimen IV/IM MS loading dose given.",
        ["Magnesium Sulfate", "Mitral Stenosis", "Multiple Sclerosis"],
        "Magnesium Sulfate",
        "Obstetric eclampsia prophylaxis context ('Pritchard regimen MS loading dose') per MoHFW LaQshya.",
    ),
    (
        "IND-022", "ambiguous_clinical", "CT",
        "Stroke emergency: Urgent NCCT head ruled out bleed; repeat CT brain planned after 24 hours.",
        ["Computed Tomography", "Chest Tube", "Clotting Time"],
        "Computed Tomography",
        "Neuroimaging radiology context ('NCCT head... repeat CT brain').",
    ),
    (
        "IND-023", "ambiguous_clinical", "CT",
        "Trauma ward: Right-sided hemopneumothorax drained via 28F intercostal CT connected to underwater seal.",
        ["Chest Tube", "Computed Tomography", "Clotting Time"],
        "Chest Tube",
        "Thoracic trauma drainage context ('28F intercostal CT connected to underwater seal').",
    ),
    (
        "IND-024", "ambiguous_clinical", "CT",
        "Pre-op hematology screen in rural PHC: Bleeding time 3 min, CT 6 min by capillary glass tube method.",
        ["Clotting Time", "Computed Tomography", "Chest Tube"],
        "Clotting Time",
        "Coagulation screening context ('Bleeding time 3 min, CT 6 min').",
    ),
    (
        "IND-025", "ambiguous_clinical", "BP",
        "Hypertension OPD: BP recorded as 148/92 mmHg in right arm sitting posture.",
        ["Blood Pressure", "Benzoyl Peroxide", "Bipolar"],
        "Blood Pressure",
        "Vital signs measurement context ('148/92 mmHg').",
    ),
    (
        "IND-026", "ambiguous_clinical", "BP",
        "Dermatology OPD: Mild comedonal acne vulgaris; apply 2.5% BP gel thinly over affected areas at night.",
        ["Benzoyl Peroxide", "Blood Pressure", "Bipolar"],
        "Benzoyl Peroxide",
        "Topical acne therapy context ('2.5% BP gel over affected areas').",
    ),
    (
        "IND-027", "ambiguous_clinical", "PR",
        "Triage vitals: Temp 99.4 F, PR 104/min regular, RR 20/min, SpO2 98% on room air.",
        ["Pulse Rate", "Per Rectum", "Partial Remission"],
        "Pulse Rate",
        "Vital signs context ('PR 104/min regular').",
    ),
    (
        "IND-028", "ambiguous_clinical", "PR",
        "Surgical OPD for bleeding piles: On PR examination, internal hemorrhoids at 3 and 7 o'clock positions.",
        ["Per Rectum", "Pulse Rate", "Partial Remission"],
        "Per Rectum",
        "Proctology physical exam context ('PR examination, internal hemorrhoids').",
    ),
    (
        "IND-029", "ambiguous_clinical", "PC",
        "CBC report: Hemoglobin 11.8 g/dL, TLC 7400/mm3, PC 2.4 lakh/mm3.",
        ["Platelet Count", "After Meals", "Presenting Complaint"],
        "Platelet Count",
        "Indian CBC lab report shorthand ('PC 2.4 lakh/mm3').",
    ),
    (
        "IND-030", "ambiguous_clinical", "PC",
        "Admission clerking: PC of productive cough and evening rise of temperature for 3 weeks.",
        ["Presenting Complaint", "Platelet Count", "After Meals"],
        "Presenting Complaint",
        "Clinical history clerking context ('PC of productive cough').",
    ),
    (
        "IND-031", "ambiguous_clinical", "RA",
        "Rheumatology clinic: Morning stiffness >1 hour in MCP joints; anti-CCP positive confirming RA.",
        ["Rheumatoid Arthritis", "Room Air", "Right Atrium"],
        "Rheumatoid Arthritis",
        "Autoimmune joint disease context ('MCP joints; anti-CCP positive').",
    ),
    (
        "IND-032", "ambiguous_clinical", "RA",
        "Pulmonary ward round: Patient weaned off nasal cannula; maintaining SpO2 97% on RA.",
        ["Room Air", "Rheumatoid Arthritis", "Right Atrium"],
        "Room Air",
        "Oxygenation status context ('weaned off nasal cannula; SpO2 97% on RA').",
    ),
    (
        "IND-033", "ambiguous_clinical", "RA",
        "2D Echocardiography: Dilated RA and RV with moderate tricuspid regurgitation and PASP 48 mmHg.",
        ["Right Atrium", "Rheumatoid Arthritis", "Room Air"],
        "Right Atrium",
        "Cardiac chamber echocardiogram context ('Dilated RA and RV').",
    ),
    (
        "IND-034", "ambiguous_clinical", "PE",
        "Emergency CTPA confirmed acute bilateral PE; anticoagulation initiated with LMWH.",
        ["Pulmonary Embolism", "Pleural Effusion", "Physical Examination"],
        "Pulmonary Embolism",
        "CT pulmonary angiography context ('CTPA confirmed acute bilateral PE').",
    ),
    (
        "IND-035", "ambiguous_clinical", "PE",
        "Respiratory note: Stony dull percussion note over left base; CXR shows moderate left PE.",
        ["Pleural Effusion", "Pulmonary Embolism", "Pre-eclampsia"],
        "Pleural Effusion",
        "Chest radiography/percussion context ('Stony dull... CXR shows moderate left PE').",
    ),
    (
        "IND-036", "ambiguous_clinical", "TB",
        "Pulmonary medicine: Sputum CBNAAT detected rifampicin-sensitive pulmonary TB; registered under NTEP.",
        ["Tuberculosis", "Total Bilirubin", "Tuberculin"],
        "Tuberculosis",
        "Indian National TB Elimination Programme (NTEP) sputum diagnosis context.",
    ),
    (
        "IND-037", "ambiguous_clinical", "TB",
        "LFT panel: SGOT 110 U/L, SGPT 142 U/L, ALP 180 U/L, TB 3.2 mg/dL with direct 2.4 mg/dL.",
        ["Total Bilirubin", "Tuberculosis", "Tuberculin"],
        "Total Bilirubin",
        "Liver function test context ('TB 3.2 mg/dL with direct 2.4 mg/dL').",
    ),
    (
        "IND-038", "ambiguous_clinical", "SLE",
        "Immunology clinic: Malar rash, oral ulcers, ANA and dsDNA positive consistent with SLE flare.",
        ["Systemic Lupus Erythematosus", "Slit Lamp Examination", "Shortness of Breath"],
        "Systemic Lupus Erythematosus",
        "Autoimmune rheumatology context ('Malar rash, ANA and dsDNA positive').",
    ),
    (
        "IND-039", "ambiguous_clinical", "SLE",
        "Cornea clinic: On SLE, anterior chamber shows 2+ cells and keratic precipitates.",
        ["Slit Lamp Examination", "Systemic Lupus Erythematosus", "Subcutaneous"],
        "Slit Lamp Examination",
        "Ophthalmology anterior segment exam context ('anterior chamber shows 2+ cells').",
    ),
    (
        "IND-040", "ambiguous_clinical", "PA",
        "Radiology request: Chest X-ray PA view to rule out cardiomegaly and pulmonary Kochs.",
        ["Posteroanterior", "Pulmonary Artery", "Pernicious Anemia"],
        "Posteroanterior",
        "Chest radiograph projection context ('Chest X-ray PA view').",
    ),
    (
        "IND-041", "ambiguous_clinical", "PA",
        "Cardiology catheterization: Mean PA pressure measured at 34 mmHg with normal wedge pressure.",
        ["Pulmonary Artery", "Posteroanterior", "Pernicious Anemia"],
        "Pulmonary Artery",
        "Hemodynamic catheterization context ('Mean PA pressure 34 mmHg').",
    ),
    (
        "IND-042", "ambiguous_clinical", "ASD",
        "Pediatric cardiology: Ostium secundum ASD measuring 11 mm with left-to-right shunt on echo.",
        ["Atrial Septal Defect", "Autism Spectrum Disorder", "Acute Stress Disorder"],
        "Atrial Septal Defect",
        "Congenital heart disease echocardiogram context ('Ostium secundum ASD').",
    ),
    (
        "IND-043", "ambiguous_clinical", "ASD",
        "Child development clinic: 4-year-old evaluated for speech delay and poor eye contact; features of ASD.",
        ["Autism Spectrum Disorder", "Atrial Septal Defect", "Atrioventricular Block"],
        "Autism Spectrum Disorder",
        "Developmental pediatrics context ('speech delay and poor eye contact').",
    ),
    (
        "IND-044", "ambiguous_clinical", "DM",
        "Endocrine clinic: Long-standing DM complicated by peripheral neuropathy and microalbuminuria.",
        ["Diabetes Mellitus", "Diastolic Murmur", "Dermatomyositis"],
        "Diabetes Mellitus",
        "Endocrinology complication context ('peripheral neuropathy and microalbuminuria').",
    ),
    (
        "IND-045", "ambiguous_clinical", "DM",
        "Precordial auscultation: Loud S1 and mid-diastolic rumbling DM best heard at apex with bell.",
        ["Diastolic Murmur", "Diabetes Mellitus", "Dermatomyositis"],
        "Diastolic Murmur",
        "Cardiac auscultation context ('mid-diastolic rumbling DM at apex').",
    ),
    (
        "IND-046", "ambiguous_clinical", "MI",
        "CCU admission: Anterior wall ST-elevation MI thrombolysed with tenecteplase within 90 minutes.",
        ["Myocardial Infarction", "Mitral Insufficiency", "Mental Illness"],
        "Myocardial Infarction",
        "Acute coronary care context ('Anterior wall ST-elevation MI').",
    ),
    (
        "IND-047", "ambiguous_clinical", "HR",
        "ICU monitor chart: HR 118/min sinus tachycardia, BP 100/66 mmHg on noradrenaline.",
        ["Heart Rate", "Hour", "Hazard Ratio"],
        "Heart Rate",
        "ICU hemodynamic monitoring context ('HR 118/min sinus tachycardia').",
    ),
    (
        "IND-048", "ambiguous_clinical", "CRF",
        "Nephrology ward: Patient with CRF on maintenance hemodialysis twice weekly via left AV fistula.",
        ["Chronic Renal Failure", "Case Report Form", "Corticotropin Releasing Factor"],
        "Chronic Renal Failure",
        "Nephrology dialysis context ('maintenance hemodialysis via AV fistula').",
    ),

    # --- 49-80: Indian Discharge Summary & Outpatient Clerking Shorthand ---
    (
        "IND-049", "indian_discharge_shorthand", "c/o",
        "45M c/o retrosternal chest discomfort and diaphoresis since 2 hours.",
        ["Complaining Of", "Care Of", "Continue On"],
        "Complaining Of",
        "Standard Indian OPD/IPD clerking shorthand for presenting symptoms.",
    ),
    (
        "IND-050", "indian_discharge_shorthand", "h/o",
        "58F with h/o hypertension and ischemic stroke 3 years ago, now on aspirin.",
        ["History Of", "House Officer", "Hospital Onset"],
        "History Of",
        "Standard medical history shorthand in Indian discharge summaries.",
    ),
    (
        "IND-051", "indian_discharge_shorthand", "k/c/o",
        "62M k/c/o COPD on inhaled tiotropium presented with acute infective exacerbation.",
        ["Known Case Of", "Keep Care Of", "Key Cause Of"],
        "Known Case Of",
        "Ubiquitous Indian clinical shorthand for established chronic diagnosis.",
    ),
    (
        "IND-052", "indian_discharge_shorthand", "o/e",
        "o/e: Patient conscious, oriented; pallor present, no icterus, cyanosis, or pedal edema.",
        ["On Examination", "Ocular Exam", "Oral Intake"],
        "On Examination",
        "Standard physical examination section header in Indian clinical notes.",
    ),
    (
        "IND-053", "indian_discharge_shorthand", "r/v",
        "Discharged in stable condition; r/v in medicine OPD after 2 weeks with fasting sugar report.",
        ["Review", "Right Ventricle", "Residual Volume"],
        "Review",
        "Standard Indian discharge follow-up shorthand ('r/v in OPD after 2 weeks').",
    ),
    (
        "IND-054", "indian_discharge_shorthand", "f/u",
        "Post-op sutures intact; advised f/u in surgical clinic on Friday for suture removal.",
        ["Follow Up", "Fluid Output", "Fluorouracil"],
        "Follow Up",
        "Outpatient clinic return shorthand ('advised f/u in surgical clinic').",
    ),
    (
        "IND-055", "indian_discharge_shorthand", "SOB",
        "Patient c/o progressive SOB on exertion NYHA class III and orthopnea x 1 week.",
        ["Shortness of Breath", "Serum Osmolality", "Stool Occult Blood"],
        "Shortness of Breath",
        "Respiratory/cardiac symptom shorthand (ICD-10 R06.0).",
    ),
    (
        "IND-056", "indian_discharge_shorthand", "DM2",
        "Discharge diagnosis: Uncontrolled DM2 with diabetic foot ulcer, started on insulin.",
        ["Type 2 Diabetes Mellitus", "Diastolic Murmur Type 2", "Dermatomyositis"],
        "Type 2 Diabetes Mellitus",
        "Endocrine diagnosis shorthand (ICD-10 E11).",
    ),
    (
        "IND-057", "indian_discharge_shorthand", "HTN",
        "k/c/o essential HTN for 10 years, compliant with Telmisartan 40 mg OD.",
        ["Hypertension", "Hypertensive Nephropathy", "Hypotension"],
        "Hypertension",
        "Cardiovascular diagnosis shorthand (ICD-10 I10).",
    ),
    (
        "IND-058", "indian_discharge_shorthand", "IHD",
        "k/c/o IHD post-angioplasty; continue dual antiplatelet therapy and high-intensity statin.",
        ["Ischemic Heart Disease", "Idiopathic Heart Disease", "Interstitial Heart Disease"],
        "Ischemic Heart Disease",
        "Cardiology diagnosis shorthand widely used across Indian hospitals (ICD-10 I25).",
    ),
    (
        "IND-059", "indian_discharge_shorthand", "ACS",
        "Admitted via emergency with unstable angina / ACS; troponin I borderline elevated.",
        ["Acute Coronary Syndrome", "Acute Chest Syndrome", "Anticholinergic Syndrome"],
        "Acute Coronary Syndrome",
        "Emergency cardiology shorthand (ICD-10 I24).",
    ),
    (
        "IND-060", "indian_discharge_shorthand", "COPD",
        "Smoker with 30 pack-years diagnosed with COPD; advised smoking cessation and vaccination.",
        ["Chronic Obstructive Pulmonary Disease", "Community Outpatient Department", "Cardiopulmonary Disease"],
        "Chronic Obstructive Pulmonary Disease",
        "Pulmonology diagnosis shorthand (ICD-10 J44).",
    ),
    (
        "IND-061", "indian_discharge_shorthand", "CKD",
        "Stage 4 CKD secondary to diabetic nephropathy; avoid NSAIDs and nephrotoxic drugs.",
        ["Chronic Kidney Disease", "Creatine Kinase Deficiency", "Congenital Kidney Defect"],
        "Chronic Kidney Disease",
        "Nephrology diagnosis shorthand (ICD-10 N18).",
    ),
    (
        "IND-062", "indian_discharge_shorthand", "CLD",
        "Ethanol-related CLD with portal hypertension and moderate ascites; advised salt restriction.",
        ["Chronic Liver Disease", "Chronic Lung Disease", "Congenital Liver Defect"],
        "Chronic Liver Disease",
        "Gastroenterology/hepatology shorthand standard in Indian wards (ICD-10 K74).",
    ),
    (
        "IND-063", "indian_discharge_shorthand", "CVA",
        "Acute ischemic CVA involving left MCA territory with right hemiparesis.",
        ["Cerebrovascular Accident", "Costovertebral Angle", "Central Venous Access"],
        "Cerebrovascular Accident",
        "Neurology stroke shorthand (ICD-10 I63/I64).",
    ),
    (
        "IND-064", "indian_discharge_shorthand", "CCF",
        "Elderly male admitted with decompensated CCF, bilateral basal crepitations, and raised JVP.",
        ["Congestive Cardiac Failure", "Chronic Cardiac Fibrosis", "Coronary Collateral Flow"],
        "Congestive Cardiac Failure",
        "Indian cardiology shorthand for heart failure (ICD-10 I50).",
    ),
    (
        "IND-065", "indian_discharge_shorthand", "DVT",
        "Unilateral calf swelling post-immobilization; venous Doppler confirmed left popliteal DVT.",
        ["Deep Vein Thrombosis", "Diastolic Ventricular Time", "Distal Venous Tear"],
        "Deep Vein Thrombosis",
        "Vascular thrombosis shorthand (ICD-10 I80.2).",
    ),
    (
        "IND-066", "indian_discharge_shorthand", "ATT",
        "Started on weight-band fixed-dose combination ATT (HRZE) for sputum-positive tuberculosis.",
        ["Anti-Tubercular Therapy", "Antithrombin Test", "Acute Trauma Team"],
        "Anti-Tubercular Therapy",
        "Indian NTEP / RNTCP tuberculosis treatment shorthand.",
    ),
    (
        "IND-067", "indian_discharge_shorthand", "ORS",
        "Pediatric diarrhea without severe dehydration: Advise WHO low-osmolarity ORS after each loose stool.",
        ["Oral Rehydration Solution", "Operating Room Suite", "Orthopedic Rehab Service"],
        "Oral Rehydration Solution",
        "WHO / MoHFW IMNCI diarrheal management shorthand.",
    ),
    (
        "IND-068", "indian_discharge_shorthand", "AGE",
        "Child admitted with AGE, 6 episodes of watery stools and vomiting; managed with IV fluids and zinc.",
        ["Acute Gastroenteritis", "Arterial Gas Embolism", "Advanced Glycation Endproduct"],
        "Acute Gastroenteritis",
        "Common Indian pediatric/medicine admission shorthand (ICD-10 A09).",
    ),
    (
        "IND-069", "indian_discharge_shorthand", "LRTI",
        "Febrile cough with crepitations and leukocytosis treated as bacterial LRTI.",
        ["Lower Respiratory Tract Infection", "Liver Renal Thyroid Index", "Left Radial Tendon Injury"],
        "Lower Respiratory Tract Infection",
        "ICMR antimicrobial stewardship respiratory diagnosis shorthand.",
    ),
    (
        "IND-070", "indian_discharge_shorthand", "URTI",
        "Afebrile coryza and sore throat diagnosed as viral URTI; symptomatic saline drops advised.",
        ["Upper Respiratory Tract Infection", "Urinary Tract Infection", "Ureteric Reflux Index"],
        "Upper Respiratory Tract Infection",
        "Outpatient respiratory shorthand (ICD-10 J06.9).",
    ),
    (
        "IND-071", "indian_discharge_shorthand", "UTI",
        "Dysuria and suprapubic tenderness with pyuria on urine routine; empirical oral antibiotic for UTI.",
        ["Urinary Tract Infection", "Upper Tract Inflammation", "Uterine Tone Index"],
        "Urinary Tract Infection",
        "Standard urology/medicine diagnosis shorthand (ICD-10 N39.0).",
    ),
    (
        "IND-072", "indian_discharge_shorthand", "GERD",
        "Postprandial heartburn and acid regurgitation improved with lifestyle modification for GERD.",
        ["Gastroesophageal Reflux Disease", "Generalized Renal Disease", "Gastric Erosion Disorder"],
        "Gastroesophageal Reflux Disease",
        "Gastroenterology diagnosis shorthand (ICD-10 K21).",
    ),
    (
        "IND-073", "indian_discharge_shorthand", "BPH",
        "68M with nocturia and poor urinary stream; USG shows 48 g prostate consistent with BPH.",
        ["Benign Prostatic Hyperplasia", "Bilateral Pulmonary Hemorrhage", "Brachial Plexus Hypoplasia"],
        "Benign Prostatic Hyperplasia",
        "Urology diagnosis shorthand (ICD-10 N40).",
    ),
    (
        "IND-074", "indian_discharge_shorthand", "LSCS",
        "Obstetric summary: Emergency LSCS performed for fetal distress; healthy male baby delivered.",
        ["Lower Segment Cesarean Section", "Left Sided Chest Surgery", "Lumbar Spine Canal Stenosis"],
        "Lower Segment Cesarean Section",
        "Standard Indian OBG surgical shorthand (MoHFW maternity records).",
    ),
    (
        "IND-075", "indian_discharge_shorthand", "ANC",
        "Primigravida at 28 weeks attending regular ANC clinic; tetanus toxoid and IFA tablets issued.",
        ["Antenatal Care", "Absolute Neutrophil Count", "Acute Necrotizing Colitis"],
        "Antenatal Care",
        "Obstetric clinic context ('28 weeks... tetanus toxoid and IFA') per MoHFW.",
    ),
    (
        "IND-076", "ambiguous_clinical", "ANC",
        "Oncology ward CBC: TLC 1200/mm3 with ANC 420/mm3; neutropenic precautions initiated.",
        ["Absolute Neutrophil Count", "Antenatal Care", "Acute Neuropathy Care"],
        "Absolute Neutrophil Count",
        "Hematology/oncology febrile neutropenia context ('TLC 1200 with ANC 420').",
    ),
    (
        "IND-077", "indian_discharge_shorthand", "NBM",
        "Pre-operative order: Keep patient NBM from midnight prior to morning cholecystectomy.",
        ["Nil By Mouth", "Normal Bowel Movement", "Newborn Medicine"],
        "Nil By Mouth",
        "Standard Indian surgical pre-op fasting shorthand (equivalent to NPO).",
    ),
    (
        "IND-078", "indian_discharge_shorthand", "B/L",
        "Respiratory exam: B/L air entry equal, no wheeze or crepitations.",
        ["Bilateral", "Basal", "Blood Level"],
        "Bilateral",
        "Standard Indian physical exam shorthand ('B/L air entry equal').",
    ),
    (
        "IND-079", "indian_discharge_shorthand", "S/P",
        "Patient S/P appendicectomy day 3; tolerating soft diet and passing flatus.",
        ["Status Post", "Systolic Pressure", "Suprapubic"],
        "Status Post",
        "Post-procedure surgical ward shorthand ('S/P appendicectomy day 3').",
    ),
    (
        "IND-080", "indian_discharge_shorthand", "NAD",
        "Systemic examination: CVS S1 S2 normal, CNS intact, per abdomen soft, NAD.",
        ["No Abnormality Detected", "Nicotinamide Adenine Dinucleotide", "No Acute Distress"],
        "No Abnormality Detected",
        "Ubiquitous Indian clinical examination shorthand meaning normal findings.",
    ),

    # --- 81-100: Laboratory, Radiology, Procedure, & Pharmacology Shorthands ---
    (
        "IND-081", "laboratory_radiology", "WNL",
        "Pre-employment health check: ECG, chest X-ray, and routine blood counts are WNL.",
        ["Within Normal Limits", "With No Limits", "Whole Nerve Latency"],
        "Within Normal Limits",
        "Standard clinical reporting shorthand for normal test results.",
    ),
    (
        "IND-082", "laboratory_radiology", "RBS",
        "Casualty screening: Glucometer RBS is 286 mg/dL; urine ketones negative.",
        ["Random Blood Sugar", "Red Blood Sediment", "Renal Biopsy Score"],
        "Random Blood Sugar",
        "Indian emergency/OPD capillary glucose shorthand (ICMR diabetes guidelines).",
    ),
    (
        "IND-083", "laboratory_radiology", "FBS",
        "Diabetes clinic lab slip: Repeat FBS and PPBS after 1 month of metformin titration.",
        ["Fasting Blood Sugar", "Fetal Blood Sampling", "Foreign Body Sensation"],
        "Fasting Blood Sugar",
        "Indian glycemic monitoring pair ('FBS and PPBS') per ICMR diabetes guidelines.",
    ),
    (
        "IND-084", "laboratory_radiology", "PPBS",
        "Patient advised to give venous blood sample 2 hours after breakfast for PPBS.",
        ["Postprandial Blood Sugar", "Peripheral Pulse Bilateral Score", "Postpartum Bleeding Scale"],
        "Postprandial Blood Sugar",
        "2-hour post-meal blood glucose shorthand standard in India.",
    ),
    (
        "IND-085", "laboratory_radiology", "HbA1c",
        "Glycemic control suboptimal with HbA1c of 8.6%; reinforced diet and adherence.",
        ["Glycated Hemoglobin", "Hemoglobin Type A1", "Hepatic Albumin Index"],
        "Glycated Hemoglobin",
        "Standard 3-month glycemic control biomarker (ICMR/ADA).",
    ),
    (
        "IND-086", "laboratory_radiology", "LFT",
        "Monitor LFT at 2 weeks after initiating anti-tubercular therapy to detect hepatotoxicity.",
        ["Liver Function Test", "Lung Function Test", "Left Femoral Tendon"],
        "Liver Function Test",
        "Hepatic biochemical panel shorthand standard in Indian medicine.",
    ),
    (
        "IND-087", "laboratory_radiology", "KFT",
        "Pre-contrast check: Order serum KFT including urea and creatinine before CECT abdomen.",
        ["Kidney Function Test", "Knee Flexion Test", "Potassium Ferric Test"],
        "Kidney Function Test",
        "Indian laboratory shorthand for renal biochemical panel (urea/creatinine/electrolytes).",
    ),
    (
        "IND-088", "laboratory_radiology", "CBC",
        "Dengue suspect day 3: Daily CBC ordered to track hematocrit and platelet count.",
        ["Complete Blood Count", "Calcium Binding Complex", "Common Bile Canal"],
        "Complete Blood Count",
        "MoHFW National Vector Borne Disease Control Programme dengue monitoring shorthand.",
    ),
    (
        "IND-089", "laboratory_radiology", "USG",
        "Right hypochondrial pain: USG whole abdomen showed multiple gallstones without CBD dilatation.",
        ["Ultrasonography", "Urine Specific Gravity", "Upper Segment Gastrectomy"],
        "Ultrasonography",
        "Standard Indian radiology shorthand for ultrasound imaging.",
    ),
    (
        "IND-090", "laboratory_radiology", "NCCT",
        "Flank pain radiating to groin: NCCT KUB revealed a 6 mm right vesicoureteric junction calculus.",
        ["Non-Contrast Computed Tomography", "Nerve Conduction CT", "Nasal Cannula CT"],
        "Non-Contrast Computed Tomography",
        "Standard Indian radiology shorthand for non-contrast CT scan.",
    ),
    (
        "IND-091", "laboratory_radiology", "CECT",
        "Acute pancreatitis day 5: CECT abdomen ordered to assess pancreatic necrosis.",
        ["Contrast-Enhanced Computed Tomography", "Cardiac Echo CT", "Central Endothelial Cell Test"],
        "Contrast-Enhanced Computed Tomography",
        "Standard Indian radiology shorthand for contrast-enhanced CT scan.",
    ),
    (
        "IND-092", "laboratory_radiology", "ECG",
        "Palpitations in OPD: 12-lead ECG shows sinus rhythm at 84/min with no ST-T changes.",
        ["Electrocardiogram", "Echocardiogram", "Endoscopic Gastroscopy"],
        "Electrocardiogram",
        "Cardiac electrical tracing shorthand (WHO/ICD).",
    ),
    (
        "IND-093", "laboratory_radiology", "ECHO",
        "Pre-op cardiac fitness: Transthoracic ECHO shows LVEF 60% and no regional wall motion abnormality.",
        ["Echocardiogram", "Electrocardiogram", "Endoscopic Cholangiogram"],
        "Echocardiogram",
        "Cardiac ultrasound shorthand.",
    ),
    (
        "IND-094", "pharmacology_specialty", "PTCA",
        "Discharge summary: Primary PTCA with drug-eluting stent to LAD done; TIMI III flow achieved.",
        ["Percutaneous Transluminal Coronary Angioplasty", "Prothrombin Time Clotting Assay", "Post-Traumatic Chest Aspiration"],
        "Percutaneous Transluminal Coronary Angioplasty",
        "Interventional cardiology procedure shorthand widely used in India.",
    ),
    (
        "IND-095", "pharmacology_specialty", "CABG",
        "Triple vessel coronary artery disease; cardiothoracic surgery advised elective CABG.",
        ["Coronary Artery Bypass Grafting", "Cardiac Aortic Balloon Guide", "Chronic Atrial Bypass"],
        "Coronary Artery Bypass Grafting",
        "Cardiothoracic surgical revascularization shorthand.",
    ),
    (
        "IND-096", "pharmacology_specialty", "NSAID",
        "Avoid over-the-counter NSAID painkillers given history of peptic ulcer bleed and CKD.",
        ["Non-Steroidal Anti-Inflammatory Drug", "Neonatal Sepsis Antibiotic Dose", "Neurological Sensory Aid"],
        "Non-Steroidal Anti-Inflammatory Drug",
        "WHO/RxNorm drug class abbreviation.",
    ),
    (
        "IND-097", "pharmacology_specialty", "PPI",
        "Co-prescribed oral PPI once daily before breakfast for gastroprotection while on dual antiplatelets.",
        ["Proton Pump Inhibitor", "Postpartum Infection", "Peripheral Pulse Index"],
        "Proton Pump Inhibitor",
        "Pharmacology drug class abbreviation (RxNorm).",
    ),
    (
        "IND-098", "dosing_shorthand", "STAT",
        "Acute anaphylaxis in ward: Administer Inj. Adrenaline 0.5 mg IM anterolateral thigh STAT.",
        ["Immediately", "Twice Daily", "At Bedtime"],
        "Immediately",
        "Latin 'statim' emergency medication administration order.",
    ),
    (
        "IND-099", "dosing_shorthand", "IV",
        "Severe community-acquired pneumonia: Start Inj. Ceftriaxone 1 g IV every 12 hours after sensitivity test.",
        ["Intravenous", "Intravitreal", "Four"],
        "Intravenous",
        "Parenteral route of administration shorthand (RxNorm).",
    ),
    (
        "IND-100", "indian_discharge_shorthand", "OPD",
        "Patient stabilized and discharged; advised to report to Cardiology OPD on Monday morning.",
        ["Outpatient Department", "Obstructive Pulmonary Disease", "Ophthalmic Drop"],
        "Outpatient Department",
        "Standard Indian hospital ambulatory clinic shorthand.",
    ),
]


def build_indian_dataset() -> list[dict[str, Any]]:
    """Build and validate the 100-item Indian clinical abbreviation dataset."""
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_sentences: set[str] = set()

    for item_id, category, abbr, sentence, candidates, expected, note in _RAW_ITEMS:
        assert item_id not in seen_ids, f"Duplicate ID: {item_id}"
        assert sentence not in seen_sentences, f"Duplicate sentence: {sentence}"
        assert abbr in sentence, f"Abbreviation '{abbr}' missing from sentence in {item_id}"
        assert expected in candidates, f"Expected '{expected}' not in candidates for {item_id}"
        seen_ids.add(item_id)
        seen_sentences.add(sentence)

        items.append(
            {
                "id": item_id,
                "category": category,
                "abbreviation": abbr,
                "sentence": sentence,
                "candidates": candidates,
                "expected_expansion": expected,
                "annotation_note": note,
                "source_type": "synthetic_authored_from_public_guidelines",
            }
        )

    if len(items) != 100:
        raise ValueError(f"Expected exactly 100 items, got {len(items)}")
    return items


def save_indian_dataset(output_path: str | Path = "data/test/indian_clinical_100.json") -> Path:
    """Write the 100-item dataset with provenance metadata to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    items = build_indian_dataset()

    payload = {
        "metadata": {
            "name": "Indian Clinical Practice Abbreviation Test Set (100 items)",
            "version": "1.0.0",
            "num_items": len(items),
            "contains_real_patient_data": False,
            "references": [
                "MoHFW Standard Treatment Guidelines (India)",
                "ICMR Standard Treatment Workflows & Antimicrobial Guidelines",
                "WHO Essential Medicines & ICD-10",
                "RxNorm / NTEP Clinical Terminology",
            ],
            "note": "Independently authored held-out evaluation set; never mixed into training.",
        },
        "items": items,
    }

    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info("Saved %d Indian clinical test items to %s", len(items), out)
    return out


if __name__ == "__main__":
    save_indian_dataset()
