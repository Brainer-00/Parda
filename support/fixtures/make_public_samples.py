"""Generate public, fictional test documents with annotated sensitive glyphs."""
from pathlib import Path

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (42, 36, 30)
BLUE = (123, 68, 28)
GREEN = (76, 115, 38)
ORANGE = (33, 116, 235)
ROOT = Path("sample_media/documents")


class Document:
    def __init__(self, width, height, title, subtitle, accent):
        self.image = np.full((height, width, 3), (248, 246, 243), np.uint8)
        self.annotations = []
        self.labels = np.zeros((height, width), np.uint8)
        self.accent = accent
        cv2.rectangle(self.image, (0, 0), (width, 105), accent, -1)
        self.text(title, 42, 46, 1.18, (255, 255, 255), 2)
        self.text(subtitle, 43, 82, .65, (255, 255, 255), 1)
        cv2.rectangle(self.image, (0, height-48), (width, height), accent, -1)
        self.text("FICTIONAL SAMPLE - NOT VALID ID", 42, height-16, .72,
                  (255, 255, 255), 2)

    def text(self, value, x, y, scale, color=INK, weight=2):
        cv2.putText(self.image, value, (x, y), FONT, scale, color, weight, cv2.LINE_AA)

    def field(self, label, value, x, y, category=None, value_x=None, scale=.92):
        self.text(label, x, y, .68, self.accent)
        cv2.putText(self.labels, label, (x, y), FONT, .68, 255, 2, cv2.LINE_AA)
        vx, vy = (x, y+38) if value_x is None else (value_x, y)
        self.text(value, vx, vy, scale)
        if category:
            mask = np.zeros_like(self.labels)
            cv2.putText(mask, value, (vx, vy), FONT, scale, 255, 2, cv2.LINE_AA)
            self.annotations.append((category, mask))

    def portrait(self, x, y):
        # A fictional graphic, not a biometric sample.
        cv2.rectangle(self.image, (x, y), (x+190, y+220), (226, 225, 219), -1)
        cv2.circle(self.image, (x+95, y+77), 43, (165, 160, 146), -1, cv2.LINE_AA)
        cv2.ellipse(self.image, (x+95, y+193), (77, 62), 0, 180, 360,
                    (165, 160, 146), -1, cv2.LINE_AA)
        self.text("ILLUSTRATION", x+20, y+210, .48, INK, 1)

    def sample(self):
        return self.image, self.labels, self.annotations


def student_front():
    d = Document(1200, 680, "NORTHBRIDGE INSTITUTE OF TECHNOLOGY",
                 "STUDENT CARD | UNDERGRADUATE", BLUE)
    d.field("Name", "Ayaan Example", 45, 155, "name")
    d.field("Father Name", "Rizwan Example", 45, 245, "name")
    d.field("Reg #", "2024-FAI-0517", 45, 335, "student_id")
    d.field("Department", "Artificial Intelligence", 45, 425)
    d.field("Academic Year", "2024 - 2028", 45, 515)
    d.portrait(930, 154)
    d.field("Valid Until", "30/09/2028", 930, 467, scale=.75)
    return d.sample()


def student_back():
    d = Document(1200, 760, "NORTHBRIDGE INSTITUTE OF TECHNOLOGY",
                 "STUDENT CARD | CONTACT DETAILS", BLUE)
    d.field("Res. Address", "House 42, Demo Lane, Block 7, Gulshan-e-Iqbal, Karachi",
            45, 155, "address", scale=.77)
    d.field("Res. Tel. #", "021-00000000", 45, 250, "phone")
    d.field("Cell #", "0300-0000000", 640, 250, "phone")
    d.field("DoB", "14/10/2004", 45, 345)
    d.field("Blood Group", "A+", 640, 345)
    d.field("CNIC #", "00000-1234567-0", 45, 440, "cnic")
    d.field("In case of emergency, please inform", "Rizwan Example 0312-0000000",
            45, 545, "phone")
    d.field("Email", "ayaan.student@example.com", 45, 640, "email")
    return d.sample()


def identity_card():
    d = Document(1200, 720, "PAKISTAN | IDENTITY FORMAT TEST",
                 "CNIC-STYLE OCR FIXTURE | NOT GOVERNMENT ISSUED", GREEN)
    d.field("Name", "Jane Doe", 45, 155, "name")
    d.field("Father Name", "Alex Doe", 45, 245, "name")
    d.field("Gender", "Female", 45, 335)
    d.field("Country of Stay", "Pakistan", 350, 335)
    d.field("Identity Number", "00000-7654321-0", 45, 425, "cnic")
    d.field("Date of Birth", "19/06/2002", 45, 515)
    d.field("Date of Issue", "07/04/2025", 350, 515)
    d.field("Date of Expiry", "07/04/2035", 650, 515)
    d.portrait(950, 155)
    return d.sample()


def biodata():
    d = Document(1200, 1110, "BIODATA FORM",
                 "PERSONAL INFORMATION | FICTIONAL APPLICANT RECORD", BLUE)
    rows = [
        ("Full Name", "Jane Doe", "name"),
        ("Guardian Name", "Alex Doe", "name"),
        ("CNIC", "00000-7654321-0", "cnic"),
        ("Registration ID", "APP-2026-0482", "student_id"),
        ("Phone Number", "+92 300 0000000", "phone"),
        ("Email Address", "jane.doe@example.com", "email"),
        ("Residential Address", "House 42, Demo Lane, Block 7, Gulshan-e-Iqbal, Karachi", "address"),
        ("Date of Birth", "19/06/2002", None),
        ("Department", "Artificial Intelligence", None),
        ("Emergency Contact", "Alex Doe 0312-0000000", "phone"),
    ]
    for row, (label, value, category) in enumerate(rows):
        y = 153+92*row
        d.field(label, value, 45, y, category, scale=.79 if category=="address" else .92)
    return d.sample()


SAMPLES = {
    "student-card-front.png": student_front,
    "student-card-back.png": student_back,
    "identity-card.png": identity_card,
    "jane-doe-biodata.png": biodata,
}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for filename, sample in SAMPLES.items():
        if not cv2.imwrite(str(ROOT / filename), sample()[0]):
            raise SystemExit(f"Could not create {filename}")
        print(f"Created {ROOT / filename}")


if __name__ == "__main__":
    main()
