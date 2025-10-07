import json
from fetch_rss import get_latest_items
from ner_pipeline import extract_entities

# ✅ ดึงข่าวจาก RSS ไทยรัฐ (10 ข่าวล่าสุด)
results = []
items = get_latest_items("https://www.thairath.co.th/rss/news", limit=10)
print(items[0])

for i, item in enumerate(items, start=1):
    print(f"📰 กำลังประมวลผลข่าวที่ {i}: {item['title']}")
    text = item.get("content", "")
    if not text.strip():
        continue  # ข้ามข่าวที่ไม่มีเนื้อหา
    ner_result = extract_entities(text)
    ner_result["url"] = item.get("link") or item.get("url") or item.get("guid", "")
    ner_result["title"] = item["title"]
    results.append(ner_result)

# ✅ เซฟผลทั้งหมด
with open("all_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n✅ วิเคราะห์ข่าวทั้งหมด {len(results)} ข่าว และบันทึกแล้ว → all_results.json")
