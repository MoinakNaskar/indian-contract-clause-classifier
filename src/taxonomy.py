"""Label taxonomy and the rules that map source labels / clause headings onto it."""
import re

LABELS = [
    "governing_law", "dispute_resolution", "indemnity", "limitation_of_liability",
    "force_majeure", "confidentiality", "termination", "assignment",
    "intellectual_property", "payment_and_taxes", "notices",
    "representations_warranties", "insurance", "boilerplate",
]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

# LEDGAR (LexGLUE) provision labels -> taxonomy. Anything not listed is dropped.
LEDGAR_MAP = {
    "Governing Laws": "governing_law", "Applicable Laws": "governing_law",
    "Arbitration": "dispute_resolution", "Jurisdictions": "dispute_resolution",
    "Consent To Jurisdiction": "dispute_resolution", "Submission To Jurisdiction": "dispute_resolution",
    "Venues": "dispute_resolution",
    "Indemnifications": "indemnity", "Indemnity": "indemnity",
    "Confidentiality": "confidentiality",
    "Terminations": "termination",
    "Assignments": "assignment", "Assigns": "assignment",
    "Intellectual Property": "intellectual_property",
    "Payments": "payment_and_taxes", "Fees": "payment_and_taxes", "Taxes": "payment_and_taxes",
    "Tax Withholdings": "payment_and_taxes", "Withholdings": "payment_and_taxes",
    "Notices": "notices",
    "Representations": "representations_warranties", "Warranties": "representations_warranties",
    "Insurances": "insurance",
    "Amendments": "boilerplate", "Waivers": "boilerplate", "No Waivers": "boilerplate",
    "Severability": "boilerplate", "Entire Agreements": "boilerplate", "Integration": "boilerplate",
    "Counterparts": "boilerplate", "Modifications": "boilerplate",
}

# Heading rules for Indian contracts, checked in order (first match wins).
HEADING_RULES = [
    ("force_majeure", r"force\s*majeure"),
    ("governing_law", r"governing\s+law|applicable\s+law"),
    ("dispute_resolution", r"arbitrat|dispute|conciliation|jurisdiction|adjudicat"),
    ("limitation_of_liability", r"limit\w*\s+(of|on)\s+liabilit|liabilit\w*\s+(cap|limit)|exclusion\s+of\s+(implied|liabil)|consequential|\w[’']s\s+liability$"),
    ("indemnity", r"indemn"),
    ("confidentiality", r"confidential|secrecy|non[- ]disclosure"),
    ("termination", r"terminat"),
    ("assignment", r"assignment|assign\b|restriction\w*\s+on\s+assign|change\s+(in|of)\s+(ownership|control)"),
    ("intellectual_property", r"intellectual\s+property|\bcopyright|\bpatent|proprietary\s+rights"),
    ("payment_and_taxes", r"payment|tariff|\bfees?\b|invoic|billing|\btax|\bgst\b|duties\s+and\s+taxes"),
    ("notices", r"^notices?$|^notices?\s+(and|&)\s+communications?$|^communications?$|^address(es)?\s+for\s+notices?$"),
    ("representations_warranties", r"represent|warrant"),
    ("insurance", r"insurance|subrogation"),
    ("boilerplate", r"amendment|(?<![’']s )waiver(?!\s+of\s+(sovereign\s+)?immunit|\s+of\s+subrogation)|severab|entire\s+agreement|counterpart"),
]
_COMPILED = [(l, re.compile(p, re.I)) for l, p in HEADING_RULES]

# Sub-clause headings whose topic is outside the taxonomy even when they sit inside a matching Article
# (e.g. "Duty to Mitigate" under "Governing Law and Dispute Resolution", "Retention in Escrow Account" under
# "Defects Liability after Termination", "Performance Bank Guarantee/ Payment on Order Instrument").
# Such clauses are dropped rather than labelled from their Article.
SKIP_HEADING = re.compile(
    r"mitigat|escrow|guarantee|performance\s+security|defects?\s+liabilit|liability\s+for\s+defects|retention|"
    r"inspection\s+by|condition\s+survey|requisition|survival|other\s+rights\s+and\s+obligations|change\s+in\s+law|"
    r"parties\s+to\s+perform|no\s+liability\s+for\s+other|certified\s+accounts|notice\s+and\s+contest", re.I)
SKIP_ARTICLE = re.compile(r"defects?\s+liabilit", re.I)


def skip_heading(heading: str) -> bool:
    return bool(heading and SKIP_HEADING.search(heading))


def skip_article(article: str) -> bool:
    return bool(article and SKIP_ARTICLE.search(article))


def label_from_heading(heading: str):
    h = re.sub(r"\s+", " ", heading.strip().lower())
    for label, rx in _COMPILED:
        if rx.search(h):
            return label
    return None
