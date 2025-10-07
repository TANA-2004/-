# -*- coding: utf-8 -*-
import streamlit as st
import json
from ner_pipeline import extract_entities

st.set_page_config(page_title="Thai News NER (PER/ORG/LOC/DATE)", layout="wide")

st.title("Thai News NER (PER/ORG/LOC/DATE)")
st.caption("Model: pythainlp/thainer-corpus-v2-base-model + Thai date normalization")

default_text = "เมื่อวันที่ 7 ต.ค. 2568 พล.อ.ประยุทธ์ จันทร์โอชา แถลงข่าวที่ทำเนียบรัฐบาลในกรุงเทพฯ โดยบริษัท ปตท. จำกัด (มหาชน) เปิดเผยความร่วมมือกับ มหาวิทยาลัยสงขลานครินทร์"
text = st.text_area("ใส่ข่าวภาษาไทย", value=default_text, height=160)

if st.button("สกัดชื่อ (Extract)"):
    with st.spinner("กำลังประมวลผล..."):
        result = extract_entities(text)
    st.subheader("ผลลัพธ์ (JSON)")
    st.code(json.dumps(result, ensure_ascii=False, indent=2), language="json")

    st.subheader("Entities")
    cols = st.columns(4)
    for i, lab in enumerate(["PER","ORG","LOC","DATE"]):
        with cols[i]:
            st.markdown(f"**{lab}**")
            items = result["entities"].get(lab, [])
            if not items:
                st.write("-")
            else:
                for it in items:
                    norm = it.get("normalized","")
                    span = it.get("span","")
                    if norm:
                        st.write(f"- {it['text']}  \n  _{norm}_  \n  `{span}`")
                    else:
                        st.write(f"- {it['text']}  \n  `{span}`")

# URL fetch section
from fetch_news import fetch_news_from_url
st.divider()
st.subheader("ดึงจากลิงก์ข่าว (ตัวเลือก)")
url = st.text_input("ใส่ลิงก์ข่าว", "https://www.thairath.co.th/news/politic/2901234")
if st.button("ดึงจาก URL และวิเคราะห์"):
    with st.spinner("กำลังดึงข่าว..."):
        fetched = fetch_news_from_url(url)
    st.text_area("เนื้อหาข่าวที่ดึงได้", fetched[:6000], height=220)
    with st.spinner("กำลังวิเคราะห์..."):
        result = extract_entities(fetched)
    st.subheader("ผลลัพธ์ (JSON)")
    st.code(json.dumps(result, ensure_ascii=False, indent=2), language="json")
