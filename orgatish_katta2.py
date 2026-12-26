import torch, time
import sentencepiece as spm
from model import KMXModel

torch.set_num_threads(4)
sp = spm.SentencePieceProcessor(model_file="token.model")
matn = open("matn_50mb.txt", encoding="utf-8").read()
matn += "\n" + open("katta_matn.txt", encoding="utf-8").read() * 5
tokenlar = sp.encode(matn)
data = torch.tensor(tokenlar, dtype=torch.long)
print("tokenlar:", len(data), "lugat:", sp.vocab_size(), flush=True)

model = KMXModel(sp.vocab_size(), olcham=512, boshlar=8, qatlamlar=8, kontekst=256)
print("parametr:", sum(p.numel() for p in model.parameters()), flush=True)
import os
if os.path.exists("kmx_katta2.pt"):  # davom
    model.load_state_dict(torch.load("kmx_katta2.pt")["model"])
    print("davom ettirildi", flush=True)
opt = torch.optim. AdamW(model.parameters(), lr=6e-4)

def bolak():
    b = torch.randint(len(data) - 257, (8,))
    x = torch.stack([data[i:i+256] for i in b])
    y = torch.stack([data[i+1:i+257] for i in b])
    return x, y

boshlanish = time.time()
for qadam in range(10001):
    x, y = bolak()
    _, yoqotish = model(x, y)
    opt.zero_grad()
    yoqotish.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if qadam % 100 == 0:
        print(qadam, "yoqotish:", round(yoqotish.item(), 3),
              "daqiqa:", round((time.time() - boshlanish) / 60, 1), flush=True)
    if qadam % 500 == 0 and qadam > 0:
        torch.save({"model": model.state_dict()}, "kmx_katta2.pt")

torch.save({"model": model.state_dict()}, "kmx_katta2.pt")
boshlangich = torch.tensor([sp.encode("O'zbekiston")])
print(sp.decode(model.yoz(boshlangich, 100)[0].tolist()))
