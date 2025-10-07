# -*- coding: utf-8 -*-
from fetch_rss import get_latest_items
from ner_pipeline import extract_entities

FEED = "https://www.thairath.co.th/rss/news"  # เปลี่ยนเป็นฟีดอื่นได้

def main():
    items = get_latest_items(FEED, limit=5)
    for i, item in enumerate(items, 1):
        print(f"=== ข่าว #{i}: {item['title']}")
        res = extract_entities(item["content"])
        print(res)
        print("-" * 80)

if __name__ == "__main__":
    main()
