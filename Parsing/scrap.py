import os
import re
import json
import difflib
import traceback

import pymupdf
import pytesseract
from PIL import Image
from io import BytesIO
from docx import Document

from config import RESUME_PATH, PARSED_RESUME_PATH


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

MIN_CHARS_PER_PAGE = 50
OCR_DPI = 300
HEADER_FRACTION = 0.15
LINE_TOLERANCE = 5

OUTPUT_PATH = PARSED_RESUME_PATH

PDF_LIKE = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
SUPPORTED = PDF_LIKE | {".docx", ".txt"}


# --------------------------------------------------
# 2. HEADINGS & NORMALIZATION
# --------------------------------------------------

HEADINGS = {
    # Skills
    "SKILLS": "SKILLS",
    "TECHNICAL SKILLS": "SKILLS",
    "CORE SKILLS": "SKILLS",
    "KEY SKILLS": "SKILLS",
    "SKILLS & TOOLS": "SKILLS",
    # Education
    "EDUCATION": "EDUCATION",
    "ACADEMIC BACKGROUND": "EDUCATION",
    "EDUCATIONAL QUALIFICATIONS": "EDUCATION",
    # Experience
    "EXPERIENCE": "EXPERIENCE",
    "WORK EXPERIENCE": "EXPERIENCE",
    "PROFESSIONAL EXPERIENCE": "EXPERIENCE",
    "EMPLOYMENT HISTORY": "EXPERIENCE",
    "WORK HISTORY": "EXPERIENCE",
    "PROFESSIONAL HISTORY": "EXPERIENCE",
    "CAREER HISTORY": "EXPERIENCE",
    "INTERNSHIPS": "EXPERIENCE",
    "INTERNSHIP EXPERIENCE": "EXPERIENCE",
    "OPEN SOURCE": "EXPERIENCE",
    "OPEN SOURCE EXPERIENCE": "EXPERIENCE",
    "RESEARCH EXPERIENCE": "EXPERIENCE",
    # Projects
    "PROJECTS": "PROJECTS",
    "ACADEMIC PROJECTS": "PROJECTS",
    "PERSONAL PROJECTS": "PROJECTS",
    "KEY PROJECTS": "PROJECTS",
    "PROJECT EXPERIENCE": "PROJECTS",
    "RESEARCH PROJECT": "PROJECTS",
    "RESEARCH PROJECTS": "PROJECTS",
    # Awards
    "AWARDS": "AWARDS",
    "HONORS & AWARDS": "AWARDS",
    "ACHIEVEMENTS": "AWARDS",
    "ACADEMIC ACHIEVEMENTS": "AWARDS",
    "SCHOLARSHIPS": "AWARDS",
    # Other sections
    "COURSEWORK": "COURSEWORK",
    "RELEVANT COURSEWORK": "COURSEWORK",
    "INTERESTS": "INTERESTS",
    "HOBBIES": "INTERESTS",
    "CERTIFICATIONS": "CERTIFICATIONS",
    "CERTIFICATES": "CERTIFICATIONS",
    "COURSES & CERTIFICATIONS": "CERTIFICATIONS",
    "SUMMARY": "SUMMARY",
    "PROFESSIONAL SUMMARY": "SUMMARY",
    "OBJECTIVE": "SUMMARY",
    "CAREER OBJECTIVE": "SUMMARY",
    "POSITIONS OF RESPONSIBILITY": "EXTRACURRICULAR",
    "EXTRACURRICULAR": "EXTRACURRICULAR",
    "EXTRACURRICULAR ACTIVITIES": "EXTRACURRICULAR",
    "LANGUAGES": "LANGUAGES",
    "PUBLICATIONS": "PUBLICATIONS",
}

norm = lambda s: re.sub(r"[^A-Z&]", "", s.upper())

NORM = {norm(k): v for k, v in HEADINGS.items()}

BULLET_RE = re.compile(r"^[®«»•*·▪●■□◦►\-–—]\s+")


def clean_line(line):
    """Remove leading bullet symbols."""
    return BULLET_RE.sub("", line.strip())


def match_heading(line):
    """Identify standard resume section headings."""

    if len(line.split()) > 4:
        return None

    n = norm(line)

    if len(n) < 5:
        return None

    hit = difflib.get_close_matches(n, NORM, n=1, cutoff=0.85)

    return NORM[hit[0]] if hit else None


# --------------------------------------------------
# 3. COLUMN DETECTION
# --------------------------------------------------


def column_split(words, width):
    """Find the widest empty vertical strip between columns."""

    covered = [False] * (int(width) + 2)

    for w in words:
        x0 = max(0, int(w[0]))
        x1 = min(int(width), int(w[2]))

        for x in range(x0, x1 + 1):
            covered[x] = True

    best_len = 0
    best_start = None
    start = None

    for x in range(int(width * 0.2), int(width * 0.8)):
        if not covered[x]:
            start = x if start is None else start

            if x - start + 1 > best_len:
                best_len = x - start + 1
                best_start = start

        else:
            start = None

    return best_start + best_len / 2 if best_len >= 8 else None


# --------------------------------------------------
# 4. RECONSTRUCT LINES FROM WORDS
# --------------------------------------------------


def to_lines(words):
    """Group words into lines using their y position."""

    words = sorted(words, key=lambda w: (w[1], w[0]))

    lines = []
    cur = []
    cur_y = None

    def flush():
        text = " ".join(x[4] for x in sorted(cur, key=lambda a: a[0]))

        text = clean_line(text)

        if text:
            lines.append(text)

    for w in words:
        if cur_y is not None and abs(w[1] - cur_y) > LINE_TOLERANCE:
            flush()
            cur.clear()

        if not cur:
            cur_y = w[1]

        cur.append(w)

    if cur:
        flush()

    return lines


# --------------------------------------------------
# 5. PDF / IMAGE SECTIONIZATION
# --------------------------------------------------


def sectionize(path):
    """
    Extract text and sections from PDFs and images.
    Uses the normal text layer first and OCR when necessary.
    """

    sections = {"header": []}
    raw_text_pages = []

    column_state = {}

    with pymupdf.open(path) as doc:
        for page_index, page in enumerate(doc):
            # Try normal text extraction
            tp = page.get_textpage()

            words = page.get_text("words", textpage=tp)

            page_text = page.get_text(textpage=tp).strip()

            # Use OCR if insufficient text is found
            if len(page_text) < MIN_CHARS_PER_PAGE:
                print(f"  [OCR] page {page_index + 1}")

                tp = page.get_textpage_ocr(full=True, dpi=OCR_DPI, language="eng")

                words = page.get_text("words", textpage=tp)

                page_text = page.get_text(textpage=tp).strip()

            raw_text_pages.append(page_text)

            # Extract header from first page
            if page_index == 0:
                head_y = page.rect.height * HEADER_FRACTION

                sections["header"] += to_lines([w for w in words if w[1] < head_y])

                body = [w for w in words if w[1] >= head_y]

            else:
                body = list(words)

            # Detect columns
            mid = column_split(body, page.rect.width)

            if mid is None:
                cols = [body]

            else:
                cols = [
                    [w for w in body if (w[0] + w[2]) / 2 < mid],
                    [w for w in body if (w[0] + w[2]) / 2 >= mid],
                ]

            # Extract sections from each column
            for ci, col in enumerate(cols):
                current = column_state.get(ci, "other")

                for line in to_lines(col):
                    name = match_heading(line)

                    if name:
                        current = name
                        sections.setdefault(current, [])

                    else:
                        sections.setdefault(current, []).append(line)

                column_state[ci] = current

    sections = {k: "\n".join(v) for k, v in sections.items() if v}

    raw_text = "\n".join(raw_text_pages).strip()

    return sections, raw_text


# --------------------------------------------------
# 6. DOCX / TXT / OCR HELPERS
# --------------------------------------------------


def parse_docx_normal(file_path):

    doc = Document(file_path)

    text = "\n".join(p.text for p in doc.paragraphs)

    for table in doc.tables:
        for row in table.rows:
            text += "\n" + " | ".join(cell.text for cell in row.cells)

    return text.strip()


def parse_txt_normal(file_path):

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()


def ocr_image(image):

    return pytesseract.image_to_string(image).strip()


def ocr_docx(file_path):
    """OCR every image embedded in a DOCX."""

    doc = Document(file_path)

    text = ""

    for rel in doc.part.rels.values():
        if "image" in rel.reltype:
            image = Image.open(BytesIO(rel.target_part.blob))

            text += ocr_image(image) + "\n"

    return text.strip()


# --------------------------------------------------
# 7. SECTION EXTRACTION FOR PLAIN TEXT
# --------------------------------------------------


def extract_sections_from_text(text):

    sections = {"header": []}

    current = "header"

    for line in text.splitlines():
        stripped = clean_line(line)

        if not stripped:
            continue

        name = match_heading(stripped)

        if name:
            current = name
            sections.setdefault(current, [])

        else:
            sections.setdefault(current, []).append(stripped)

    return {k: "\n".join(v) for k, v in sections.items() if v}


# --------------------------------------------------
# 8. INDIVIDUAL PROJECT AND EXPERIENCE EXTRACTION
# --------------------------------------------------

ACTION_VERBS = (
    "developed",
    "developing",
    "built",
    "building",
    "designed",
    "designing",
    "created",
    "creating",
    "implemented",
    "implementing",
    "integrated",
    "integrating",
    "worked",
    "working",
    "managed",
    "managing",
    "led",
    "leading",
    "performed",
    "performing",
    "achieved",
    "addressed",
    "used",
    "using",
    "deployed",
    "deploying",
    "optimized",
    "optimizing",
    "explored",
    "exploring",
    "evaluated",
    "evaluating",
    "conducted",
    "conducting",
    "engineered",
    "maintained",
    "maintaining",
    "investigated",
    "investigating",
    "contributed",
    "contributing",
    "analyzed",
    "analysed",
    "trained",
    "training",
    "researched",
    "researching",
    "proposed",
    "proposing",
    "implemented",
    "analyzed",
)

ROLE_WORDS = (
    "engineer",
    "developer",
    "intern",
    "analyst",
    "manager",
    "researcher",
    "consultant",
    "designer",
    "scientist",
    "architect",
    "lead",
    "trainee",
    "programmer",
    "associate",
    "administrator",
    "specialist",
    "executive",
    "officer",
)

DATE_TOKEN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
    r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?|"
    r"(?:19|20)\d{2})"
)

DATE_RANGE_RE = re.compile(
    rf"\b{DATE_TOKEN}\s*(?:-|–|—|to)\s*"
    rf"(?:{DATE_TOKEN}|present|current|now)\b",
    re.IGNORECASE,
)


def get_clean_lines(text):
    """Return non-empty cleaned lines."""

    return [
        clean_line(line).strip()
        for line in text.splitlines()
        if clean_line(line).strip()
    ]


def starts_with_action(line):
    """Check whether a line begins with an action verb."""

    line = line.strip().lower()

    return any(re.match(rf"^{re.escape(verb)}\b", line) for verb in ACTION_VERBS)


def is_date_line(line):
    """Check whether a line contains an employment date range."""

    return bool(DATE_RANGE_RE.search(line))


# --------------------------------------------------
# 8A. PROJECT SEPARATION
# --------------------------------------------------


def is_project_title(lines, index):
    """
    Identify a likely project title.

    A title is generally followed by a description
    beginning with an action verb.
    """

    line = lines[index]

    # Titles are generally short
    if len(line.split()) > 14:
        return False

    if len(line) > 120:
        return False

    # A description line is not a title
    if starts_with_action(line):
        return False

    if is_date_line(line):
        return False

    if line.endswith((".", "!", "?", ":")):
        return False

    if index + 1 >= len(lines):
        return False

    next_line = lines[index + 1]

    # Most common format:
    # Project title
    # Developed ...
    if starts_with_action(next_line):
        return True

    # Alternative format:
    # Project title
    # Technologies: Python, Django
    if re.match(
        r"^(technologies|tech stack|tools|description)\s*:", next_line, re.IGNORECASE
    ):
        return True

    return False


def split_projects(project_text):
    """
    Split one PROJECTS section into individual projects.

    Returns:
        [
            {
                "title": "Project name",
                "text": "Complete project description"
            }
        ]
    """

    lines = get_clean_lines(project_text)

    if not lines:
        return []

    starts = []

    # Find all likely project titles
    for i in range(len(lines)):
        if is_project_title(lines, i):
            starts.append(i)

    # If no title is detected, preserve the section
    # rather than losing its content.
    if not starts:
        return [{"title": lines[0], "text": "\n".join(lines)}]

    projects = []

    for i, start in enumerate(starts):
        if i + 1 < len(starts):
            end = starts[i + 1]

        else:
            end = len(lines)

        entry_lines = lines[start:end]

        if not entry_lines:
            continue

        projects.append({"title": entry_lines[0], "text": "\n".join(entry_lines)})

    return projects


# --------------------------------------------------
# 8B. EXPERIENCE SEPARATION
# --------------------------------------------------


def find_experience_starts(lines):
    """
    Find likely beginnings of employment entries.

    Date ranges are used as the primary separator.
    """

    starts = []

    for i, line in enumerate(lines):
        if not is_date_line(line):
            continue

        start = i

        # A resume may place the company and job title
        # immediately before the date.
        #
        # Include up to two preceding header lines.
        for j in range(i - 1, max(-1, i - 3), -1):
            previous = lines[j]

            # Do not include a description/bullet
            if starts_with_action(previous):
                break

            if previous.endswith((".", "!", "?")):
                break

            start = j

        starts.append(start)

    return sorted(set(starts))


def find_experience_starts_without_dates(lines):
    """
    Fallback for resumes that do not contain date ranges.

    Looks for lines containing common job-role words.
    """

    starts = []

    for i, line in enumerate(lines):
        lower = line.lower()

        has_role = any(
            re.search(rf"\b{re.escape(word)}\b", lower) for word in ROLE_WORDS
        )

        if not has_role:
            continue

        if starts_with_action(line):
            continue

        if len(line.split()) > 12:
            continue

        start = i

        # Include a preceding company name if it looks
        # like a separate header line.
        if i > 0:
            previous = lines[i - 1]

            if (
                not starts_with_action(previous)
                and not previous.endswith((".", "!", "?"))
                and not is_date_line(previous)
            ):
                start = i - 1

        starts.append(start)

    return sorted(set(starts))


def split_experience(experience_text):
    """
    Split an EXPERIENCE section into individual jobs.

    Each entry contains:
        title
        text

    Date ranges are the primary separators.
    Job-title patterns are used as a fallback.
    """

    lines = get_clean_lines(experience_text)

    if not lines:
        return []

    # First try date-based detection
    starts = find_experience_starts(lines)

    # If no dates exist, use job-title detection
    if not starts:
        starts = find_experience_starts_without_dates(lines)

    # If no boundaries are found, preserve the entire section
    if not starts:
        return [{"title": lines[0], "text": "\n".join(lines)}]

    experiences = []

    for i, start in enumerate(starts):
        if i + 1 < len(starts):
            end = starts[i + 1]

        else:
            end = len(lines)

        entry_lines = lines[start:end]

        if not entry_lines:
            continue

        # Extract title/header lines.
        # Stop when the description begins.
        header_lines = []

        for line in entry_lines:
            if starts_with_action(line):
                break

            header_lines.append(line)

        if header_lines:
            title = " | ".join(header_lines[:2])

        else:
            title = entry_lines[0]

        experiences.append({"title": title, "text": "\n".join(entry_lines)})

    return experiences


# --------------------------------------------------
# 9. PROCESS ONE RESUME
# --------------------------------------------------


def failed(filename, reason):

    print(f"  [FAILED] {reason}")

    return {
        "filename": filename,
        "status": "failed",
        "raw_text": "",
        "sections": None,
        "projects": [],
        "experience": [],
    }


def process_resume(file_path):

    filename = os.path.basename(file_path)

    ext = os.path.splitext(file_path)[1].lower()

    print(f"\nProcessing: {filename}")

    try:
        # PDF and image files
        if ext in PDF_LIKE:
            sections, text = sectionize(file_path)

        # DOCX files
        elif ext == ".docx":
            text = parse_docx_normal(file_path)

            if not text.strip():
                print("  [OCR] docx images")

                text = ocr_docx(file_path)

            sections = extract_sections_from_text(text) if text.strip() else None

        # TXT files
        elif ext == ".txt":
            text = parse_txt_normal(file_path)

            sections = extract_sections_from_text(text) if text.strip() else None

        else:
            return failed(filename, "unsupported file type")

        if not text.strip():
            return failed(filename, "no text found even after OCR")

        if sections is None:
            sections = {}

        # ------------------------------------------
        # NEW: Separate individual projects
        # ------------------------------------------

        projects = split_projects(sections.get("PROJECTS", ""))

        # ------------------------------------------
        # NEW: Separate individual experiences
        # ------------------------------------------

        experiences = split_experience(sections.get("EXPERIENCE", ""))

        print(f"  Projects found: {len(projects)}")
        print(f"  Experiences found: {len(experiences)}")

        return {
            "filename": filename,
            "status": "success",
            # Original extracted content
            "raw_text": text,
            "sections": sections,
            # New individually separated content
            "projects": projects,
            "experience": experiences,
        }

    except Exception as e:
        traceback.print_exc()

        return failed(filename, f"error: {e}")


# --------------------------------------------------
# 10. PROCESS FOLDER & SAVE JSON
# --------------------------------------------------


def process_folder(folder_path):

    results = []

    for filename in sorted(os.listdir(folder_path)):
        file_path = os.path.join(folder_path, filename)

        if not os.path.isfile(file_path):
            continue

        if os.path.splitext(filename)[1].lower() not in SUPPORTED:
            continue

        results.append(process_resume(file_path))

    # Save JSON
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    ok = sum(r["status"] == "success" for r in results)

    print(f"\nResults saved to: {OUTPUT_PATH}")

    print(
        f"Processed {len(results)} resumes ({ok} succeeded, {len(results) - ok} failed)"
    )

    return results


# --------------------------------------------------
# 11. ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    folder_path = str(RESUME_PATH).strip().strip('"')

    if not os.path.isdir(folder_path):
        print("Invalid folder path.")

    else:
        process_folder(folder_path)
