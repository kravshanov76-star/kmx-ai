import torch, sys
from model import KMXModel

saqlangan = torch.load("kmx_katta.pt")
harflar = saqlangan["harflar"]
stoi = {h: i for i, h in enumerate(harflar)}
itos = {i: h for h, i in stoi.items()}
model = KMXModel(len(harflar), olcham=192, boshlar=6, qatlamlar=4, kontekst=128)
model.load_state_dict(saqlangan["model"])
model.eval()

boshlanish = sys.argv[1] if len(sys.argv) > 1 else "salom, men "
idx = torch.tensor([[stoi.get(h, 0) for h in boshlanish]])
print("".join(itos[i] for i in model.yoz(idx, 300)[0].tolist()))
