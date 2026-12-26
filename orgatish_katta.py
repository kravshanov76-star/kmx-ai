import torch, time
torch.set_num_threads(4)
from model import KMXModel

matn = open("katta_matn.txt", encoding="utf-8").read()
harflar = sorted(set(matn))
stoi = {h: i for i, h in enumerate(harflar)}
itos = {i: h for h, i in stoi.items()}
data = torch.tensor([stoi[h] for h in matn], dtype=torch.long)
print("harflar:", len(harflar), "matn:", len(data), flush=True)

model = KMXModel(len(harflar), olcham=192, boshlar=6, qatlamlar=4, kontekst=128)
print("parametr:", sum(p.numel() for p in model.parameters()), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

def bolak():
    b = torch.randint(len(data) - 129, (8,))
    x = torch.stack([data[i:i+128] for i in b])
    y = torch.stack([data[i+1:i+129] for i in b])
    return x, y

boshlanish = time.time()
for qadam in range(10001):
    x, y = bolak()
    _, yoqotish = model(x, y)
    opt.zero_grad()
    yoqotish.backward()
    opt.step()
    if qadam % 100 == 0:
        print(qadam, "yoqotish:", round(yoqotish.item(), 3),
              "daqiqa:", round((time.time() - boshlanish) / 60, 1), flush=True)
    if qadam % 500 == 0 and qadam > 0:
        torch.save({"model": model.state_dict(), "harflar": harflar}, "kmx_katta.pt")

torch.save({"model": model.state_dict(), "harflar": harflar}, "kmx_katta.pt")
boshlangich = torch.tensor([[stoi.get(h, 0) for h in "salom, men "]])
print("".join(itos[i] for i in model.yoz(boshlangich, 300)[0].tolist()))
