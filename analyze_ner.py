import json, glob, collections

# ตัวนับจำนวน
count_per = collections.Counter()
count_org = collections.Counter()

# 🔍 ดึงข้อมูลจากทุกไฟล์ในโฟลเดอร์ out/
for path in glob.glob("*.json"):  # ✅ อ่านทุกไฟล์ .json ในโฟลเดอร์ปัจจุบัน
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # นับชื่อบุคคล
    for p in data["entities"]["PER"]:
        count_per[p["text"]] += 1
    # นับชื่อองค์กร
    for o in data["entities"]["ORG"]:
        count_org[o["text"]] += 1

# 🧾 แสดงผล
print("บุคคลที่ถูกพูดถึงมากที่สุด:")
for name, freq in count_per.most_common(10):
    print(f"  {name}: {freq} ครั้ง")

print("\nองค์กรที่ถูกพูดถึงมากที่สุด:")
for name, freq in count_org.most_common(10):
    print(f"  {name}: {freq} ครั้ง")
