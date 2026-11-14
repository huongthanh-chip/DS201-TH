import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

def read_conll(path: str) -> list[dict]:
    """Đọc token và nhãn BIO theo câu."""
    data = []
    tokens = []
    tags = []

    with open(path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                if tokens:
                    data.append({"tokens": tokens, "tags": tags})
                    tokens, tags = [], []
                continue

            token, tag = line.rsplit(maxsplit=1)
            tokens.append(token)
            tags.append(tag)

    if tokens:
        data.append({"tokens": tokens, "tags": tags})

    return data


def collate_fn(items: list[dict]) -> dict:
    """Padding theo câu dài nhất trong batch."""
    lengths = torch.tensor(
        [len(item["input_ids"]) for item in items], dtype=torch.long
    )
    max_len = int(lengths.max())

    input_ids = torch.stack([
        F.pad(item["input_ids"], (0, max_len - len(item["input_ids"])), value=0)
        for item in items
    ])
    labels = torch.stack([
        F.pad(item["label"], (0, max_len - len(item["label"])), value=-100)
        for item in items
    ])

    return {
        "input_ids": input_ids,  # (bs, max_len)
        "lengths": lengths,      # (bs,)
        "label": labels          # (bs, max_len)
    }


class Vocab:
    def __init__(self, train_path: str):
        self.pad = "<pad>"
        self.unk = "<unk>"

        data = read_conll(train_path)
        all_words = set()
        labels = set()
        for item in data:
            all_words.update(item["tokens"])
            labels.update(item["tags"])

        # 0 = <pad>, 1 = <unk>, các từ khác bắt đầu từ 2
        self.w2i = {
            self.pad : 0,
            self.unk : 1
        }

        # word -> idx 
        for idx, word in enumerate(sorted(all_words), start=2):
            self.w2i[word] = idx

        # idx -> word 
        self.i2w = {idx: word for word, idx in self.w2i.items()}

        # label -> idx
        self.l2i = {label: idx for idx, label in enumerate(sorted(labels))}

        # idx -> label
        self.i2l = {idx: label for label, idx in self.l2i.items()}

    @property
    def len(self) -> int:
        return len(self.w2i)    # kích thước vocab -> số dòng của Embedding

    @property
    def n_labels(self) -> int:
        return len(self.l2i)    

    @property
    def pad_idx(self) -> int:
        return self.w2i[self.pad]
    
    # chuyển câu thành tensor số 
    def encode_sentence(self, tokens: list[str]) -> torch.Tensor:
        ids = [
            self.w2i.get(token, self.w2i[self.unk])
            for token in tokens
        ]
        return torch.tensor(ids, dtype=torch.long)

    # Chuyển label thành số 
    def encode_label(self, tags: list[str]) -> torch.Tensor:
        ids = [self.l2i[tag] for tag in tags]
        return torch.tensor(ids, dtype=torch.long)

    # chuyển idx -> label 
    def decode_label(self, label_ids: torch.Tensor) -> list:
        label_ids = label_ids.tolist()
        labels = [self.i2l[idx] for idx in label_ids]
        return labels


class PhoNER(Dataset):
    def __init__(self, path: str, vocab: Vocab):
        self._data = read_conll(path)
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> dict:
        item = self._data[idx]
        return {
            "input_ids": self.vocab.encode_sentence(item["tokens"]),
            "label": self.vocab.encode_label(item["tags"])
        }
