import torch
from flask import Flask, request, jsonify, Response
from model import KMXModel

saqlangan = torch.load("kmx_katta.pt")
harflar = saqlangan["harflar"]
stoi = {h: i for i, h in enumerate(harflar)}
itos = {i: h for h, i in stoi.items()}
model = KMXModel(len(harflar), olcham=192, boshlar=6, qatlamlar=4, kontekst=128)
model.load_state_dict(saqlangan["model"])
model.eval()

app = Flask(__name__)

@app.route("/api/yoz", methods=["POST"])
def yoz():
    boshlanish = request.json.get("matn", "salom, men ")
    idx = torch.tensor([[stoi.get(h, 0) for h in boshlanish]])
    chiqish = model.yoz(idx, 200)[0].tolist()
    return jsonify({"javob": "".join(itos[i] for i in chiqish)})

@app.route("/")
def bosh():
    return "KMX AI ishlayapti"


@app.route("/v1/chat/completions", methods=["POST"])
def chat():
    xabarlar = request.json.get("messages", [])
    oxirgi = ""
    for x in reversed(xabarlar):
        if x.get("role") == "user" and isinstance(x.get("content"), str):
            oxirgi = x["content"]
            break
    boshlanish = f"Savol: {oxirgi}\nJavob:"
    idx = torch.tensor([[stoi.get(h, 0) for h in boshlanish]])
    chiqish = model.yoz(idx, 200)[0].tolist()
    matn = "".join(itos[i] for i in chiqish)
    javob = matn[len(boshlanish):].split("\nSavol:")[0].strip()
    javob = javob or matn
    if request.json.get("stream"):
        import json as _json
        def oqim():
            bolak = {"choices": [{"delta": {"content": javob}}]}
            yield "data: " + _json.dumps(bolak) + "\n\n"
            yield "data: [DONE]\n\n"
        return Response(oqim(), mimetype="text/event-stream")
    return jsonify({"choices": [{"message": {"role": "assistant", "content": javob}}]})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001)
