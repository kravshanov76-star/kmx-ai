import urllib.request, urllib.parse, json, time

matnlar = []
for i in range(30):
    url = "https://uz.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "random",
        "grnnamespace": 0, "grnlimit": 20,
        "prop": "extracts", "explaintext": 1, "exlimit": "max"})
    sorov = urllib.request.Request(url, headers={"User-Agent": "KMX-AI/1.0"})
    javob = json.load(urllib.request.urlopen(sorov, timeout=30))
    for sahifa in javob.get("query", {}).get("pages", {}).values():
        if sahifa.get("extract"):
            matnlar.append(sahifa["extract"])
    print(i + 1, "jami belgi:", sum(len(m) for m in matnlar), flush=True)
    time.sleep(5)

open("viki_matn.txt", "w", encoding="utf-8").write("\n\n".join(matnlar))
print("tayyor:", sum(len(m) for m in matnlar), "belgi")
