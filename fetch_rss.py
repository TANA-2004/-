# -*- coding: utf-8 -*-
import feedparser
from typing import List, Dict
from fetch_news import fetch_news_from_url

def get_latest_items(feed_url: str, limit: int = 5) -> List[Dict]:
    """
    อ่าน RSS แล้วดึง title/link/content ของแต่ละข่าว (content จากหน้าเว็บจริง)
    """
    rss = feedparser.parse(feed_url)
    items = []
    for entry in rss.entries[:limit]:
        url = entry.link
        title = entry.title
        try:
            content = fetch_news_from_url(url)
        except Exception:
            content = ""
        items.append({"title": title, "url": url, "content": content})
    return items
