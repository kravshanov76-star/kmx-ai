import bz2, re
import xml.etree.ElementTree as ET

chiqish = open("viki_toza.txt", "w", encoding="utf-8")
jami = 0
soni = 0
with bz2.open("viki.xml.bz2", "rb") as f:
    for hodisa, element in ET.iterparse(f, events=("end",)):
        if element.tag.endswith("}text") and element.text:
            matn = element.text
            if matn.startswith("#REDIRECT") or len(matn) < 300:
                element.clear()
                continue
            matn = re.sub(r"\{\{[^}]*\}\}", "", matn)
            matn = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", matn)
            matn = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", matn)
            matn = re.sub(r"={2,}[^=]+={2,}", "", matn)
            matn = re.sub(r"<[^>]+>", "", matn)
            matn = matn.replace("&nbsp;", " ").replace("&amp;", "&")
            matn = "\n".join(q for q in matn.split("\n") if not q.strip().startswith(("|", "!", "{|")))
            matn = matn.replace("'''", "").replace("''", "")
            matn = re.sub(r"\n{3,}", "\n\n", matn).strip()
            if len(matn) > 300:
                chiqish.write(matn + "\n\n")
                jami += len(matn)
                soni += 1
                if soni % 5000 == 0:
                    print(soni, "maqola,", jami, "belgi", flush=True)
        element.clear()
chiqish.close()
print("tayyor:", soni, "maqola,", jami, "belgi")
