import torch
from model import KMXModel

matn = open("matn.txt", encoding="utf-8").read() * 20
harflar = sorted(set(matn))
stoi = {h: i for i, h in enumerate(harflar)}
itos = {i: h for h, i in stoi.items()}
data = torch.tensor([stoi[h] for h in matn], dtype=torch.long)
print("harflar:", len(harflar), "matn:", len(data))

model = KMXModel(len(harflar))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

def bolak():
    boshlanish = torch.randint(len(data) - 129, (16,))
    x = torch.stack([data[i:i+128] for i in boshlanish])
    y = torch.stack([data[i+1:i+129] for i in boshlanish])
    return x, y

for qadam in range(601):
    x, y = bolak()
    _, yoqotish = model(x, y)
    opt.zero_grad()
    yoqotish.backward()
    opt.step()
    if qadam % 100 == 0:
        print(qadam, "yoqotish:", round(yoqotish.item(), 3))

torch.save({"model": model.state_dict(), "harflar": harflar}, "kmx.pt")
boshlanish = torch.tensor([[stoi[h] for h in "salom, men "]])
chiqish = model.yoz(boshlanish, 200)[0].tolist()
print("".join(itos[i] for i in chiqish))
