"""Parse -> validate (fail closed) -> version filter -> chunk."""
import hashlib, json, re
from dataclasses import dataclass, asdict
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

CHUNK_STRATEGY = "heading_v1"


@dataclass(frozen=True)
class Document:
    doc_id: str
    tenant_id: str
    acl_tags: tuple
    effective_date: str
    source_uri: str
    text: str
    checksum: str


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.meta, self.out, self.skip, self.head = {}, [], 0, ""

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and a.get("name"):
            self.meta[a["name"]] = a.get("content") or ""
        if tag in ("script", "style", "title"):
            self.skip += 1
        if re.fullmatch("h[1-6]", tag):
            self.out.append("\n# ")
        elif tag in ("p", "li", "tr", "div", "pre"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "title"):
            self.skip = max(0, self.skip - 1)
        if re.fullmatch("h[1-6]", tag):
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def parse(path: Path) -> dict:
    """Markdown: front matter. HTML: <meta> tags. PDF/TXT: <file>.meta.json sidecar."""
    ext = path.suffix.lower()
    if ext == ".md":
        raw = path.read_text(encoding="utf-8")
        m = re.match(r"---\n(.*?)\n---\n(.*)", raw, re.S)
        if not m:
            return {"text": raw}
        meta = dict(l.split(":", 1) for l in m[1].splitlines() if ":" in l)
        meta = {k.strip(): v.strip() for k, v in meta.items()}
        if "acl_tags" in meta:
            meta["acl_tags"] = [t.strip() for t in meta["acl_tags"].split(",")]
        return {**meta, "text": m[2]}
    if ext == ".html":
        p = _Text()
        p.feed(path.read_text(encoding="utf-8"))
        meta = dict(p.meta)
        if "acl_tags" in meta:
            meta["acl_tags"] = meta["acl_tags"].split(",")
        return {**meta, "text": "".join(p.out)}
    side = Path(str(path) + ".meta.json")
    meta = json.loads(side.read_text()) if side.exists() else {}
    if ext == ".pdf":
        import pdfplumber  # optional dependency, only needed for PDFs
        with pdfplumber.open(path) as pdf:
            return {**meta, "text": "\n".join(pg.extract_text() or "" for pg in pdf.pages)}
    if ext == ".txt":
        return {**meta, "text": path.read_text(encoding="utf-8")}
    raise ValueError("unsupported type")


def validate(p: dict):
    errors, vals = [], {}
    for key in ("doc_id", "tenant_id", "source_uri", "text", "effective_date"):
        v = p.get(key)
        vals[key] = v.strip() if isinstance(v, str) else ""
        if not vals[key]:
            errors.append(f"MISSING_OR_INVALID_{key.upper()}")
    tags = p.get("acl_tags")
    if (not isinstance(tags, (list, tuple)) or not tags
            or not all(isinstance(t, str) and t.strip() for t in tags)):
        errors.append("INVALID_ACL_TAGS")
    if vals["text"] and len(vals["text"]) < 20:
        errors.append("TEXT_TOO_SHORT")
    try:
        vals["effective_date"] = date.fromisoformat(vals["effective_date"]).isoformat()
    except ValueError:
        errors.append("BAD_EFFECTIVE_DATE")
    digest = hashlib.sha256(vals["text"].encode()).hexdigest()
    if p.get("checksum") is not None and p["checksum"] != digest:
        errors.append("CHECKSUM_MISMATCH")
    if errors:
        return None, errors
    return Document(acl_tags=tuple(sorted({t.strip() for t in tags})), checksum=digest, **vals), []


def load_corpus(folder, as_of: date):
    """Returns (current documents, quarantine records)."""
    versions, quarantine = {}, []
    for path in sorted(Path(folder).rglob("*")):
        if not path.is_file() or path.name.endswith(".meta.json"):
            continue
        try:
            doc, errors = validate(parse(path))
        except Exception as e:  # any parser failure quarantines the file
            doc, errors = None, [f"PARSE_ERROR:{type(e).__name__}"]
        if errors:
            quarantine.append({"file": str(path), "reasons": errors})
        else:
            versions.setdefault((doc.tenant_id, doc.doc_id), []).append(doc)
    current = []
    for key, vs in sorted(versions.items()):
        live = [d for d in vs if d.effective_date <= as_of.isoformat()]
        if not live:
            continue
        newest = max(d.effective_date for d in live)
        top = {(d.checksum, d.acl_tags): d for d in live if d.effective_date == newest}
        if len(top) > 1:  # two different "current" versions: refuse to pick one
            quarantine.append({"file": "/".join(key), "reasons": ["CONFLICTING_SAME_DATE"]})
        else:
            current.extend(top.values())
    return current, quarantine


def chunk(doc: Document, max_chars=900, overlap=120):
    """Split on headings; window only oversize sections. Heading stays with its text."""
    if not 0 <= overlap < max_chars:
        raise ValueError("need 0 <= overlap < max_chars")
    out = []
    for section in re.split(r"(?m)^(?=#{1,6} )", doc.text):
        section = section.strip()
        if not section or "\n" not in section and section.startswith("#"):
            continue
        start = 0
        while True:
            seg = section[start:start + max_chars]
            key = json.dumps([doc.tenant_id, doc.doc_id, doc.checksum, CHUNK_STRATEGY,
                              max_chars, overlap, len(out)])
            meta = asdict(doc)
            meta.pop("text")
            out.append({**meta, "text": seg, "span": [start, start + len(seg)],
                        "section": section.splitlines()[0].lstrip("# "),
                        "chunk_id": hashlib.sha256(key.encode()).hexdigest()[:16]})
            if start + max_chars >= len(section):
                break
            start += max_chars - overlap
    return out
