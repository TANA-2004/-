# -*- coding: utf-8 -*-
import json, collections, pandas as pd

IN = "all_results.json"

data = json.load(open(IN, encoding="utf-8"))

cnt_per = collections.Counter()
cnt_org = collections.Counter()

for item in data:
    ents = item.get("entities", {})
    cnt_per.update(e["text"] for e in ents.get("PER", []))
    cnt_org.update(e["text"] for e in ents.get("ORG", []))

pd.DataFrame(cnt_per.most_common(20), columns=["บุคคล","จำนวนครั้ง"]).to_csv("top_person.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(cnt_org.most_common(20), columns=["องค์กร","จำนวนครั้ง"]).to_csv("top_org.csv", index=False, encoding="utf-8-sig")
print("✅ Saved top_person.csv, top_org.csv")
