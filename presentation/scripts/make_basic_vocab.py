# Basic BPE vocab 만들기 (직접 구현한 BPETokenizer.train, CPU로 약 27분).
# 실행: 저장소 루트에서  python presentation/scripts/make_basic_vocab.py
import sys, time
from pathlib import Path
sys.path.insert(0, "src")
from bpe import BPETokenizer
from configs import BASIC_DATA

corpus = Path("data/nsmc_lm_train.txt").read_text(encoding="utf-8")[:BASIC_DATA["chars"]]
t0 = time.time()
BPETokenizer(vocab_size=BASIC_DATA["vocab_size"]).train(corpus).save(BASIC_DATA["vocab_path"])
print(f"{BASIC_DATA['vocab_path']} 저장, {time.time() - t0:.0f}초")
