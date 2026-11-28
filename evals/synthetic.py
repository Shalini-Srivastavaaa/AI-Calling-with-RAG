"""Synthetic clinic handbook: realistic-looking filler (hard distractors) plus a few hidden 'needle' facts."""
import random

DEPARTMENTS = ["Cardiology", "Dermatology", "Paediatrics", "Orthopaedics", "Radiology", "Pathology", "ENT",
               "Ophthalmology", "Neurology", "Physiotherapy", "Dental Care", "Gynaecology", "Nutrition", "Pulmonology"]
SERVICES = ["consultation", "follow-up visit", "ECG", "X-ray", "ultrasound scan", "blood panel", "allergy test",
            "vaccination", "dressing change", "physiotherapy session", "eye examination", "hearing test"]
DAYS = ["Monday to Friday", "Monday to Saturday", "Tuesday to Saturday", "Monday, Wednesday and Friday",
        "weekdays", "alternate days"]
INSTRUCTIONS = ["arrive fifteen minutes early with previous reports", "carry a photo ID and the insurance card",
                "avoid eating for six hours before the visit", "bring a list of current medicines",
                "wear loose, comfortable clothing", "book at least a day in advance"]
WINGS = ["North Wing", "South Wing", "East Block", "West Block", "Annexe", "Main Building"]

# (fact hidden in the text, question to ask, expected answer)
NEEDLES = [
    ("The night-shift pharmacist at Sunrise Family Clinic is Mr. Tarun Bhalla, who works from 8 PM to 6 AM.",
     "Who is the night-shift pharmacist?", "Tarun Bhalla"),
    ("Patients collecting urgent medicines after midnight must say the code word Blue Heron at the pharmacy window.",
     "What code word do I say for urgent medicines after midnight?", "Blue Heron"),
    ("Dr. Meenakshi Rao holds the free child vaccination camp on every second Thursday of the month in Room 14.",
     "When is the free child vaccination camp and who runs it?", "second Thursday, Dr. Meenakshi Rao, Room 14"),
    ("Free flu shots are offered to patients above 65 years of age on the last Friday of October.",
     "Who gets free flu shots, and when?", "patients above 65, last Friday of October"),
    ("The clinic's therapy dog is a golden retriever named Biscuit, who visits the paediatrics ward on Wednesdays.",
     "What is the name of the clinic's therapy dog?", "Biscuit"),
]

HEADER = "# Sunrise Family Clinic - Operations Handbook\n\n"   # no "test data" label: the model would see it


def paragraph(rng: random.Random) -> str:
    dept, svc = rng.choice(DEPARTMENTS), rng.choice(SERVICES)
    start = rng.choice([7, 8, 9, 10])
    return (f"The {dept} department in the {rng.choice(WINGS)} is open {rng.choice(DAYS)} from {start}:00 AM to "
            f"{rng.randint(3, 8)}:00 PM. A {svc} costs {rng.randint(150, 2500)} rupees and the result is shared within "
            f"{rng.choice([2, 4, 6, 24, 48])} hours. Patients should {rng.choice(INSTRUCTIONS)}. "
            f"Reference note {rng.randint(10000, 99999)}: appointments are confirmed by SMS, and "
            f"cancellations made {rng.randint(1, 12)} hours before the slot are free of charge.")


def build_text(size_mb: float, seed: int = 42) -> str:
    """About size_mb of filler with every needle hidden at a random position (same seed = same text)."""
    rng = random.Random(seed)
    target = int(size_mb * 1024 * 1024)
    paragraphs, size = [], 0
    while size < target:
        p = paragraph(rng)
        paragraphs.append(p)
        size += len(p) + 2
    for fact, _, _ in NEEDLES:
        paragraphs.insert(rng.randint(0, len(paragraphs)), "NOTICE: " + fact)
    return HEADER + "\n\n".join(paragraphs) + "\n"
