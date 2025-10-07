# -*- coding: utf-8 -*-
import json, pandas as pd

IN = "all_results.json"
OUT = "NER_summary.csv"

data = json.load(open(IN, encoding="utf-8"))
rows = []
for item in data:
    ents = item.get("entities", {})
    row = {
        "title": item.get("title", ""),
        "url": item.get("url", ""),
        "PER": "|".join(e["text"] for e in ents.get("PER", [])),
        "ORG": "|".join(e["text"] for e in ents.get("ORG", [])),
        "LOC": "|".join(e["text"] for e in ents.get("LOC", [])),
        "DATE": "|".join(e.get("normalized", e["text"]) for e in ents.get("DATE", [])),
    }
    rows.append(row)

df = pd.DataFrame(rows, columns=["title","url","PER","ORG","LOC","DATE"])
# utf-8-sig ช่วยให้ Excel เปิดภาษาไทยถูกต้อง
df.to_csv(OUT, index=False, encoding="utf-8-sig")
print(f"✅ Saved {OUT} ({len(df)} rows)")
