# -*- coding: utf-8 -*-
import json, pandas as pd

IN = "all_results.json"
OUT = "NER_entities_flat.csv"

data = json.load(open(IN, encoding="utf-8"))
rows = []
for item in data:
    title = item.get("title","")
    url = item.get("url","")
    for label in ["PER","ORG","LOC","DATE"]:
        for e in item.get("entities", {}).get(label, []):
            rows.append({
                "title": title,
                "url": url,
                "label": label,
                "text": e.get("text",""),
                "normalized": e.get("normalized",""),
                "span_start": (e.get("span") or [None,None])[0],
                "span_end":   (e.get("span") or [None,None])[1],
            })
df = pd.DataFrame(rows, columns=["title","url","label","text","normalized","span_start","span_end"])
df.to_csv(OUT, index=False, encoding="utf-8-sig")
print(f"✅ Saved {OUT} ({len(df)} rows)")
