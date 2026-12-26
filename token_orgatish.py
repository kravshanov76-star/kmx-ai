import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="matn_10mb.txt,katta_matn.txt",
    model_prefix="token", vocab_size=8000,
    model_type="bpe", character_coverage=0.9995,
    pad_id=0, unk_id=1, bos_id=2, eos_id=3)

sp = spm.SentencePieceProcessor(model_file="token.model")
sinov = "Salom, men KMX Agentman. Bugun Python o'rganamiz."
print("matn:", sinov)
print("tokenlar:", sp.encode(sinov, out_type=str))
print("soni:", len(sp.encode(sinov)))
print("qayta:", sp.decode(sp.encode(sinov)))
