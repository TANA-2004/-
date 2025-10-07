# -*- coding: utf-8 -*-
import json, pandas as pd

IN = "all_results.json"
OUT = "NER_results.xlsx"

data = json.load(open(IN, encoding="utf-8"))

# ---- แผ่นสรุป: 1 แถวต่อ 1 ข่าว ----
rows = []
for item in data:
    ents = item.get("entities", {})
    rows.append({
        "title": item.get("title",""),
        "url": item.get("url",""),
        "PER":  "|".join(e["text"] for e in ents.get("PER", [])),
        "ORG":  "|".join(e["text"] for e in ents.get("ORG", [])),
        "LOC":  "|".join(e["text"] for e in ents.get("LOC", [])),
        "DATE": "|".join(e.get("normalized", e["text"]) for e in ents.get("DATE", [])),
    })
df_summary = pd.DataFrame(rows, columns=["title","url","PER","ORG","LOC","DATE"])

# ---- แผ่นละเอียด: 1 แถวต่อ 1 entity ----
flat = []
for item in data:
    title = item.get("title",""); url = item.get("url","")
    for label in ["PER","ORG","LOC","DATE"]:
        for e in item.get("entities", {}).get(label, []):
            flat.append({
                "title": title, "url": url, "label": label,
                "text": e.get("text",""), "normalized": e.get("normalized",""),
                "span_start": (e.get("span") or [None,None])[0],
                "span_end":   (e.get("span") or [None,None])[1],
            })
df_flat = pd.DataFrame(flat, columns=["title","url","label","text","normalized","span_start","span_end"])

with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    df_summary.to_excel(xw, sheet_name="summary", index=False)
    df_flat.to_excel(xw, sheet_name="entities", index=False)

print(f"✅ Saved {OUT} (summary:{len(df_summary)} rows, entities:{len(df_flat)} rows)")
