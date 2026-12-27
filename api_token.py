import torch, os
import sentencepiece as spm
from flask import Flask, request, jsonify, Response
from model import KMXModel

sp = spm.SentencePieceProcessor(model_file="token.model")
model = KMXModel(sp.vocab_size(), olcham=384, boshlar=6, qatlamlar=6, kontekst=256)
fayl = "kmx_chat.pt" if os.path.exists("kmx_chat.pt") else "kmx_token.pt"
model.load_state_dict(torch.load(fayl)["model"])
model.eval()
print("yuklandi:", fayl)

app = Flask(__name__)

@app.route("/")
def bosh():
    return "KMX AI token modeli ishlayapti"

@app.route("/v1/chat/completions", methods=["POST"])
def chat():
    xabarlar = request.json.get("messages", [])
    oxirgi = ""
    for x in reversed(xabarlar):
        if x.get("role") == "user" and isinstance(x.get("content"), str):
            oxirgi = x["content"]
            break
    boshlanish = f"Savol: {oxirgi}\nJavob:"
    idx = torch.tensor([sp.encode(boshlanish)])
    chiqish = model.yoz(idx, 120)[0].tolist()
    matn = sp.decode(chiqish)
    javob = matn[len(boshlanish):].split("Savol:")[0].strip()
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
