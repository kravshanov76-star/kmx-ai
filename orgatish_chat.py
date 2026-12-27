import torch, time, os
import sentencepiece as spm
from model import KMXModel

torch.set_num_threads(4)
sp = spm.SentencePieceProcessor(model_file="token.model")
matn = open("chat_matn.txt", encoding="utf-8").read() * 200
matn += open("katta_matn.txt", encoding="utf-8").read()
data = torch.tensor(sp.encode(matn), dtype=torch.long)
print("tokenlar:", len(data), flush=True)

model = KMXModel(sp.vocab_size(), olcham=384, boshlar=6, qatlamlar=6, kontekst=256)
if os.path.exists("kmx_token.pt"):
    model.load_state_dict(torch.load("kmx_token.pt")["model"])
    print("token modeldan davom", flush=True)
opt = torch.optim. AdamW(model.parameters(), lr=3e-4)

def bolak():
    b = torch.randint(len(data) - 257, (8,))
    x = torch.stack([data[i:i+256] for i in b])
    y = torch.stack([data[i+1:i+257] for i in b])
    return x, y

for qadam in range(2001):
    x, y = bolak()
    _, yoqotish = model(x, y)
    opt.zero_grad()
    yoqotish.backward()
    opt.step()
    if qadam % 100 == 0:
        print(qadam, "yoqotish:", round(yoqotish.item(), 3), flush=True)
    if qadam % 500 == 0 and qadam > 0:
        torch.save({"model": model.state_dict()}, "kmx_chat.pt")

torch.save({"model": model.state_dict()}, "kmx_chat.pt")
print("chat modeli tayyor")
