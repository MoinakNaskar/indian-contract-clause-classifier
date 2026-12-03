"""Split Indian model-contract text into clauses labelled by their own heading or their Article title.

Indian government model agreements (NITI Aayog / Planning Commission MCAs, Ministry of Power PPAs,
NHIDCL agreements) use a stable layout:
    ARTICLE 29
    FORCE MAJEURE
    29.1 Force Majeure
    As used in this Agreement, ...
    29.2 Non-Political Event
We take each numbered sub-clause (29.1, 29.2 ...) as one example. Its label comes from its own heading
when that heading matches a rule, otherwise from the Article title. The heading and numbering are
removed from the text so the model cannot read the answer off the heading.
"""
import re
from taxonomy import label_from_heading, skip_heading, skip_article

# the title must be empty or start with a capital, so a wrapped cross-reference such as
# "Article 14.1.1(a) or 14.1.2(a) in respect of which ..." is not taken as a new Article
ARTICLE_RX = re.compile(r"^\s*(?:ARTICLE|Article|CHAPTER|SECTION|Section)\s+([0-9IVXL]+)(?![.\d(])\s*[:.\-–]?\s*([A-Z].*|)$")
CLAUSE_RX = re.compile(r"^\s*(\d{1,2})\.(\d{1,2})\.?\s+(.*)$")
TOC_RX = re.compile(r"\.{4,}\s*\d+\s*$|\s\d{1,3}\s*$")


def _clean(t):
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\d{1,3}\s*\n", "\n", t)  # bare page numbers
    return t


def _split_heading(rest):
    """'Force Majeure As used in this ...' or 'Force Majeure' -> (heading, body_start)."""
    rest = rest.strip()
    if (rest and len(rest.split()) <= 10 and not rest.rstrip().endswith((".", ";", ":", ","))
            and rest[0].isupper()):
        return rest, ""
    m = re.match(r"^([A-Z][A-Za-z ,&'/()\-]{2,80}?)(?:\s*[:.\-–]\s+|\s{2,}|$)(.*)$", rest)
    if m and len(m.group(1).split()) <= 10:
        head, body = m.group(1).strip(), m.group(2)
        # a heading is short and mostly Title Case words
        words = [w for w in head.split() if w.isalpha()]
        caps = sum(w[0].isupper() for w in words) / max(1, len(words))
        if caps >= 0.5 or len(words) <= 3:
            return head, body
    return "", rest


def segment(text, doc_id, min_chars=120, max_chars=2000):
    lines = _clean(text).splitlines()
    out, article_title, cur = [], "", None
    pending_article = False

    def flush():
        if cur is None:
            return
        body = re.sub(r"\s+", " ", " ".join(cur["body"])).strip()
        body = re.sub(r"Draft for (discussion|comments)( purposes)?( only)?", " ", body, flags=re.I).strip()  # page watermark
        body = re.sub(r"\b\d{1,2}\.\d{1,2}(\.\d{1,2})*\b", "", body)  # drop cross-ref numbers
        body = re.sub(r"^[\s.\d]+(?=[A-Za-z(])", "", body)  # leftover ". " / ".1" at the start
        toks = body.split()
        if ("....." in cur["heading"] or re.search(r"\.{6,}", body)
                or sum(t.isdigit() for t in toks) > 0.1 * max(1, len(toks))):
            return  # table of contents, not a clause
        if body[:1].islower():
            return  # a wrapped sentence was mistaken for a numbered clause
        if skip_heading(cur["heading"]):
            return
        label = label_from_heading(cur["heading"]) if cur["heading"] else None
        src = "heading"
        if label is None and not skip_article(cur["article"]):
            label, src = label_from_heading(cur["article"]) if cur["article"] else None, "article"
        if label and len(body) >= min_chars:
            out.append({"doc_id": doc_id, "clause_no": cur["no"], "heading": cur["heading"],
                        "article": cur["article"], "label": label, "label_source": src,
                        "text": body[:max_chars]})

    for ln in lines:
        s = ln.strip()
        if not s or TOC_RX.search(s) and len(s) < 90 and ("...." in s):
            continue
        am = ARTICLE_RX.match(s)
        if am and len(s) < 90:
            flush(); cur = None
            article_title = am.group(2).strip()
            pending_article = not article_title
            continue
        if pending_article and s.isupper() and len(s) < 90:
            article_title, pending_article = s.title(), False
            continue
        pending_article = False
        cm = CLAUSE_RX.match(s)
        if cm and int(cm.group(1)) < 80:
            flush()
            head, body = _split_heading(cm.group(3))
            cur = {"no": f"{cm.group(1)}.{cm.group(2)}", "heading": head, "article": article_title,
                   "body": [body] if body else []}
            continue
        if cur is not None:
            cur["body"].append(s)
    flush()
    return out
