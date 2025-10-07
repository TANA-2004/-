import argparse
import json
import re
from typing import List, Dict, Any, Tuple
from transformers import AutoTokenizer, AutoModelForTokenClassification
from pythainlp.tokenize import word_tokenize
import torch
import dateparser
from datetime import datetime
from dateparser.search import search_dates

MODEL_NAME = "pythainlp/thainer-corpus-v2-base-model"

# ---- Thai date utilities ----
THAI_MONTHS = {
    "ม.ค.": 1, "ก.พ.": 2, "มี.ค.": 3, "เม.ย.": 4, "พ.ค.": 5, "มิ.ย.": 6,
    "ก.ค.": 7, "ส.ค.": 8, "ก.ย.": 9, "ต.ค.": 10, "พ.ย.": 11, "ธ.ค.": 12,
    "มกราคม":1,"กุมภาพันธ์":2,"มีนาคม":3,"เมษายน":4,"พฤษภาคม":5,"มิถุนายน":6,
    "กรกฎาคม":7,"สิงหาคม":8,"กันยายน":9,"ตุลาคม":10,"พฤศจิกายน":11,"ธันวาคม":12
}

DATE_PATTERNS = [
    # 7 ต.ค. 2568 / 7 ตุลาคม 2568 / 07-10-2568 / 07/10/2568
    r"\b(\d{1,2})\s*(ม\.ค\.|ก\.พ\.|มี\.ค\.|เม\.ย\.|พ\.ค\.|มิ\.ย\.|ก\.ค\.|ส\.ค\.|ก\.ย\.|ต\.ค\.|พ\.ย\.|ธ\.ค\.|มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม)\s*(\d{4})\b",
    r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b",
    # "วันที่ 7 ตุลาคม 2568"
    r"วันที่\s*(\d{1,2})\s*(ม\.ค\.|ก\.พ\.|มี\.ค\.|เม\.ย\.|พ\.ค\.|มิ\.ย\.|ก\.ค\.|ส\.ค\.|ก\.ย\.|ต\.ค\.|พ\.ย\.|ธ\.ค\.|มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม)\s*(\d{4})",
]

def be_to_ce(year: int) -> int:
    # Thai Buddhist Era to Common Era
    return year - 543 if year >= 2400 else year

def normalize_thai_date(text: str) -> List[Dict[str, Any]]:
    results = []
    for pat in DATE_PATTERNS:
        for m in re.finditer(pat, text):
            span_text = m.group(0)
            iso = None
            try:
                if len(m.groups()) == 3 and not span_text.lower().startswith("วันที่"):
                    if m.group(2) in THAI_MONTHS:
                        d = int(m.group(1))
                        mo = THAI_MONTHS[m.group(2)]
                        y = be_to_ce(int(m.group(3)))
                        iso = datetime(y, mo, d).date().isoformat()
                    else:
                        d = int(m.group(1)); mo = int(m.group(2)); y = int(m.group(3))
                        y = be_to_ce(y if y > 99 else (2000 + y))
                        iso = datetime(y, mo, d).date().isoformat()
                else:
                    d = int(m.group(1))
                    mo = THAI_MONTHS.get(m.group(2), None)
                    y = be_to_ce(int(m.group(3)))
                    if mo:
                        iso = datetime(y, mo, d).date().isoformat()
                if iso:
                    results.append({"text": span_text, "label": "DATE",
                                    "normalized": iso, "span": [m.start(), m.end()]})
            except Exception:
                pass

    # Fallback: dateparser (handles variants)
    found = search_dates(text, languages=["th"]) or []   # ← แก้บรรทัดนี้
    for chunk, dt in found:
        try:
            iso = dt.date().isoformat()
            start = text.find(chunk)
            end = start + len(chunk)
            if not any(start == r["span"][0] and end == r["span"][1] for r in results):
                results.append({"text": chunk, "label": "DATE",
                                "normalized": iso, "span": [start, end]})
        except Exception:
            continue

    results.sort(key=lambda x: x["span"][0])
    return results
# ---- NER using ThaiNER v2 base model (WangchanBERTa) ----
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
    return tokenizer, model

def tag_tokens(text: str, tokenizer, model) -> List[Tuple[str, str, int, int]]:
    """
    Returns list of (token, tag, start_char, end_char)
    Uses PyThaiNLP's word_tokenize to handle Thai spacing and model's suggestion.
    """
    cut = word_tokenize(text.replace(" ", "<_>"))
    
    # ✅ เพิ่ม truncation และ max_length=512 ตรงนี้
    inputs = tokenizer(
        cut,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )
    
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs[0]

    predictions = torch.argmax(logits, dim=2)[0].tolist()
    tags = [model.config.id2label[i] for i in predictions]

    # Reconstruct tokens with offsets
    out = []
    idx = 0
    for token_id, tag in zip(inputs["input_ids"][0], tags):
        tok = tokenizer.decode(token_id)
        if tok in ["<s>", "</s>"] or tok == "":
            continue
        if tok == "<_>":
            tok = " "
        # find position in original text (best-effort; Thai has no spaces)
        start = text.find(tok, idx)
        end = start + len(tok) if start >= 0 else -1
        if start >= 0:
            idx = end
        # fix edge case: whitespace with B-*
        if tok.isspace() and tag.startswith("B-"):
            tag = "O"
        out.append((tok, tag, start, end))
    return out

def iob_to_spans(tagged: List[Tuple[str,str,int,int]]) -> List[Dict[str,Any]]:
    """
    Merge IOB tags into entity spans; keep only PERSON/ORGANIZATION/LOCATION
    """
    spans = []
    cur = None
    for tok, tag, s, e in tagged:
        if tag.startswith("B-"):
            if cur: spans.append(cur)
            label = tag[2:]
            cur = {"text": tok, "label": label, "span":[s,e]}
        elif tag.startswith("I-") and cur and cur["label"] == tag[2:]:
            cur["text"] += tok
            cur["span"][1] = e
        else:
            if cur: spans.append(cur); cur = None
    if cur: spans.append(cur)

    # Filter only the target labels and remap to our set
    keep = {"PERSON":"PER", "ORGANIZATION":"ORG", "LOCATION":"LOC"}
    out = []
    for sp in spans:
        lab = sp["label"]
        if lab in keep:
            sp2 = {"text": sp["text"], "label": keep[lab], "span": sp["span"]}
            out.append(sp2)
    return out

def dedup_spans(spans: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    uniq = []
    seen = set()
    for sp in spans:
        key = (sp["span"][0], sp["span"][1], sp["label"])
        if key not in seen:
            seen.add(key)
            uniq.append(sp)
    return uniq

def chunk_text(text: str, chunk_chars: int = 900, overlap: int = 80):
    """
    หั่นข้อความยาวเป็นชิ้น ๆ ตามจำนวนตัวอักษร (ประมาณให้ยาวไม่เกิน 512 subword)
    overlap ช่วยกันไม่ให้ entity หลุดระหว่างรอยต่อ
    """
    n = len(text)
    i = 0
    while i < n:
        j = min(i + chunk_chars, n)
        yield (i, text[i:j])  # (offset, piece)
        if j == n:
            break
        i = j - overlap
        if i < 0:
            i = 0

def safe_encode(tokens, tokenizer, model):
    """
    เข้ารหัสแบบบังคับตัดให้ <= max_position_embeddings ของโมเดล (ส่วนใหญ่ = 512)
    """
    max_len = getattr(model.config, "max_position_embeddings", 512)
    # กันขอบ: -2 สำหรับพวก [CLS]/[SEP]
    max_len = max_len - 2 if max_len > 10 else max_len
    return tokenizer(
        tokens,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=max_len
    )

def run_ner_on_chunk(piece: str, base_offset: int, tokenizer, model):
    """
    รัน NER บนก้อนข้อความเดียว แล้วเลื่อน span กลับไปอ้างอิงตำแหน่งทั้งบทความด้วย base_offset
    """
    cut = word_tokenize(piece.replace(" ", "<_>"))
    inputs = safe_encode(cut, tokenizer, model)

    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs[0]
    predictions = torch.argmax(logits, dim=2)[0].tolist()
    tags = [model.config.id2label[i] for i in predictions]

    out = []
    idx = 0
    for token_id, tag in zip(inputs["input_ids"][0], tags):
        tok = tokenizer.decode(token_id)
        if tok in ["<s>", "</s>"] or tok == "":
            continue
        if tok == "<_>":
            tok = " "
        start = piece.find(tok, idx)
        end = start + len(tok) if start >= 0 else -1
        if start >= 0:
            idx = end
        if tok.isspace() and tag.startswith("B-"):
            tag = "O"
        # ชดเชย offset ให้เป็นตำแหน่งในทั้งบทความ
        out.append((tok, tag,
                    base_offset + (start if start >= 0 else -1),
                    base_offset + (end   if end   >= 0 else -1)))
    return iob_to_spans(out)

def extract_entities(text: str) -> Dict[str, Any]:
    tokenizer, model = load_model()

    # รันทีละก้อนแล้วรวมผล
    all_spans = []
    for offset, piece in chunk_text(text, chunk_chars=900, overlap=80):
        spans_piece = run_ner_on_chunk(piece, offset, tokenizer, model)
        all_spans.extend(spans_piece)

    # วันที่ใช้ regex/dateparser ทั้งบทความครั้งเดียว
    spans_date = normalize_thai_date(text)

    # รวม & ตัดซ้ำ
    spans = dedup_spans(all_spans + spans_date)

    # จัดกลุ่มเอาต์พุต
    grouped = {"PER": [], "ORG": [], "LOC": [], "DATE": []}
    for sp in spans:
        if sp["label"] in grouped:
            grouped[sp["label"]].append(sp)
    return {"text": text, "entities": grouped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=str, help="Thai news text to analyze")
    ap.add_argument("--file", type=str, help="Path to a UTF-8 text file with Thai news content")
    ap.add_argument("--url", type=str, help="URL ของข่าวที่จะดึงเนื้อหา")
    args = ap.parse_args()

    if not args.text and not args.file and not args.url:
        ap.error("Please provide --text or --file or --url")

    if args.url:
        from fetch_news import fetch_news_from_url
        text = fetch_news_from_url(args.url)
    else:
        text = args.text if args.text else open(args.file,"r",encoding="utf-8").read()

    result = extract_entities(text)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    import argparse
    import json
    import requests
    from bs4 import BeautifulSoup

    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=str, help="Thai news text to analyze")
    ap.add_argument("--file", type=str, help="Path to a UTF-8 text file with Thai news content")
    ap.add_argument("--url", type=str, help="URL of a Thai news article")
    args = ap.parse_args()

    # ✅ ดึงเนื้อหาข่าวจากแหล่งที่เลือก
    if args.text:
        text = args.text
    elif args.file:
        text = open(args.file, "r", encoding="utf-8").read()
    elif args.url:
        import requests
        from bs4 import BeautifulSoup

        headers = {"User-Agent": "Mozilla/5.0"}  # จำลอง browser
        html = requests.get(args.url, headers=headers, timeout=15).text
        soup = BeautifulSoup(html, "html.parser")

        # พยายามหาเนื้อหาหลัก
        article = soup.find("article") or soup.find("main") or soup

        # ดึงเฉพาะแท็กที่น่าจะเป็นเนื้อข่าว
        paragraphs = []
        for tag in article.find_all(["p", "div"], recursive=True):
            text_piece = tag.get_text(strip=True)
            if len(text_piece) > 25:  # กรองข้อความสั้น เช่น social link
                paragraphs.append(text_piece)

        text = "\n".join(paragraphs)
        print(f"📄 ดึงเนื้อหามาได้ {len(text)} ตัวอักษรแรก: {text[:200]}")

    else:
        print("❌ โปรดใส่ --text, --file หรือ --url อย่างน้อยหนึ่งอย่าง")
        exit(1)

    # ✅ ประมวลผล NER
    result = extract_entities(text)

    # ✅ เซฟผลลัพธ์เป็นไฟล์ JSON (ไม่ error กับภาษาไทย)
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("✅ บันทึกไฟล์ result.json แล้ว")



