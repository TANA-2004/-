# -*- coding: utf-8 -*-
import requests
from bs4 import BeautifulSoup

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0.0.0 Safari/537.36"
}

def _text_blocks_from_root(root):
    texts = []
    for p in root.find_all("p"):
        t = p.get_text(strip=True)
        if not t:
            continue
        if len(t) >= 25 and not t.startswith(("อ่านเพิ่มเติม", "ที่มา", "เครดิต", "ภาพ:", "คลิป:")):
            texts.append(t)
    return texts

def fetch_news_from_url(url: str, timeout: int = 15) -> str:
    """
    ดึง 'เนื้อหาข่าว' เป็นข้อความยาวจากหน้าเว็บจริง (generic approach).
    ทำความสะอาดคร่าว ๆ เพื่อตัดโฆษณา/ปุ่มแชร์
    """
    r = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
    r.encoding = "utf-8"
    soup = BeautifulSoup(r.text, "html.parser")

    # พยายามเจาะโครงสร้างบทความทั่วไปก่อน
    article = soup.find("article")
    if article:
        texts = _text_blocks_from_root(article)
        if texts:
            return "\n".join(texts)

    main = soup.find("main")
    if main:
        texts = _text_blocks_from_root(main)
        if texts:
            return "\n".join(texts)

    # fallback: กวาดทั้งหน้า
    texts = _text_blocks_from_root(soup)
    return "\n".join(texts)
