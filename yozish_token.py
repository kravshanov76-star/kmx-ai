import torch, sys
import sentencepiece as spm
from model import KMXModel

sp = spm.SentencePieceProcessor(model_file="token.model")
model = KMXModel(sp.vocab_size(), olcham=384, boshlar=6, qatlamlar=6, kontekst=256)
model.load_state_dict(torch.load("kmx_token.pt")["model"])
model.eval()
boshlanish = sys.argv[1] if len(sys.argv) > 1 else "O'zbekiston"
idx = torch.tensor([sp.encode(boshlanish)])
print(sp.decode(model.yoz(idx, 80)[0].tolist()))
