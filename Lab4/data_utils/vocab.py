import torch
import re
import json

class Vocab:
    def __init__(self, path: str, src_language: str, tgt_language: str):
        self.initialize_special_tokens()
        self.make_vocab(path, src_language, tgt_language)
        self.src_language = src_language
        self.tgt_language = tgt_language

    def initialize_special_tokens(self) -> None:
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"

        self.specials = [self.pad_token, self.bos_token, self.eos_token, self.unk_token]

        self.pad_idx = 0
        self.bos_idx = 1
        self.eos_idx = 2
        self.unk_idx = 3

    def make_vocab(self, path: str, src_language: str, tgt_language: str):
        """Build the vocabulary from the training JSON file."""
        with open(path, encoding="utf-8") as file:
            data = json.load(file)

        src_words = set()
        tgt_words = set()
        for item in data:
            src_words.update(self.preprocess_sentence(item[src_language]))
            tgt_words.update(self.preprocess_sentence(item[tgt_language]))

        src_itos = self.specials + sorted(src_words.difference(self.specials))
        self.src_itos = {i: tok for i, tok in enumerate(src_itos)}
        self.src_stoi = {tok: i for i, tok in enumerate(src_itos)}

        tgt_itos = self.specials + sorted(tgt_words.difference(self.specials))
        self.tgt_itos = {i: tok for i, tok in enumerate(tgt_itos)}
        self.tgt_stoi = {tok: i for i, tok in enumerate(tgt_itos)}

    @property
    def total_src_tokens(self) -> int:
        return len(self.src_itos)
    
    @property
    def total_tgt_tokens(self) -> int:
        return len(self.tgt_itos)
    
    def preprocess_sentence(self, sentence: str):
        sentence = sentence.lower()
        sentence = re.sub(r"\s+", " ", sentence)
        sentence = re.sub(r"!", " ! ", sentence)
        sentence = re.sub(r"\?", " ? ", sentence)
        sentence = re.sub(r":", " : ", sentence)
        sentence = re.sub(r";", " ; ", sentence)
        sentence = re.sub(r",", " , ", sentence)
        sentence = re.sub(r"\"", " \" ", sentence)
        sentence = re.sub(r"'", " ' ", sentence)
        sentence = re.sub(r"\(", " ( ", sentence)
        sentence = re.sub(r"\[", " [ ", sentence)
        sentence = re.sub(r"\)", " ) ", sentence)
        sentence = re.sub(r"\]", " ] ", sentence)
        sentence = re.sub(r"/", " / ", sentence)
        sentence = re.sub(r"\.", " . ", sentence)
        sentence = re.sub(r"-", " - ", sentence)
        sentence = re.sub(r"\$", " $ ", sentence)
        sentence = re.sub(r"\&", " & ", sentence)
        sentence = re.sub(r"\*", " * ", sentence)
        sentence = re.sub(r"%", " % ", sentence)

        sentence = " ".join(sentence.strip().split()) # remove duplicated spaces
        tokens = sentence.strip().split()

        return tokens
    
    def encode_sentence(self, sentence: str, language: str) -> torch.Tensor:
        """Convert a sentence to token IDs."""
        tokens = self.preprocess_sentence(sentence)
        stoi = self.src_stoi if language == self.src_language else self.tgt_stoi
        vec = [stoi.get(token, self.unk_idx) for token in tokens]
        vec = [self.bos_idx] + vec + [self.eos_idx]
        return torch.tensor(vec, dtype=torch.long)

    def decode_sentence(self, tensor: torch.Tensor, language: str) -> list[str]:
        sentences_ids = tensor.tolist()
        sentences = []
        itos = self.src_itos if language == self.src_language else self.tgt_itos
        for sentence_ids in sentences_ids:
            words = []
            for idx in sentence_ids:
                if idx == self.eos_idx:
                    break
                if idx not in (self.bos_idx, self.pad_idx):
                    words.append(itos[idx])
            sentences.append(" ".join(words))

        return sentences
