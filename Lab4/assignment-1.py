import os
import sys
from shutil import copyfile

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from rouge_score.rouge_scorer import RougeScorer

if not __package__:
    lab_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(lab_dir))

from Lab4.data_utils.vocab import Vocab
from Lab4.data_utils.dataset import PhoMTDataset, collate_fn
from Lab4.model.classifiers.LSTM_no_attn import Seq2seqLSTM

device = "cuda" if torch.cuda.is_available() else "cpu"


class VietnameseTokenizer:
    def tokenize(self, text: str) -> list[str]:
        return text.lower().split()


rouge_scorer = RougeScorer(["rougeL"], tokenizer=VietnameseTokenizer())

def train(epoch: int, model: nn.Module, dataloader: DataLoader, optim: torch.optim.Optimizer):
    model.train()

    running_loss = .0
    with tqdm(desc='Epoch %d - Training' % epoch, unit='it', total=len(dataloader)) as pbar:
        for it, items in enumerate(dataloader):
            # forward pass
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)

            loss = model(input_ids, output_ids)

            # backward pass
            optim.zero_grad()
            loss.backward()
            optim.step()
            running_loss += loss.item()

            pbar.set_postfix(loss=running_loss / (it + 1))
            pbar.update()

@torch.no_grad()
def evaluate_metrics(epoch: int, model: nn.Module, dataloader: DataLoader) -> dict:
    model.eval()
    rouge_sum = 0.0
    sentence_count = 0
    with tqdm(desc='Epoch %d - Evaluating' % epoch, unit='it', total=len(dataloader)) as pbar:
        for items in dataloader:
            input_ids = items["english"].to(device)
            predicted_ids = model.predict(input_ids)
            hypos = model.vocab.decode_sentence(predicted_ids, "vietnamese")

            for ref, hypo in zip(items["reference"], hypos):
                ref = " ".join(model.vocab.preprocess_sentence(ref))
                rouge_sum += rouge_scorer.score(ref, hypo)["rougeL"].fmeasure
                sentence_count += 1

            pbar.update()

    if sentence_count == 0:
        raise ValueError("The evaluation dataset is empty.")
    return {"rouge-L": rouge_sum / sentence_count}

def save_checkpoint(dict_to_save: dict, checkpoint_path: str):
    os.makedirs(checkpoint_path, exist_ok=True)
    torch.save(dict_to_save, os.path.join(checkpoint_path, "last_model.pth"))

def main(
    d_model: int,
    dropout: float,
    train_path: str,
    dev_path: str,
    test_path: str,
    checkpoint_path: str = "./Lab4/checkpoints/assignment-1"
):

    vocab = Vocab(train_path, src_language="english", tgt_language="vietnamese")

    train_dataset = PhoMTDataset(train_path, vocab)
    dev_dataset = PhoMTDataset(dev_path, vocab)
    test_dataset = PhoMTDataset(test_path, vocab)

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn
    )
    dev_dataloader = DataLoader(
        dataset=dev_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    score_name = "rouge-L"

    epoch = 0
    learning_rate = 0.01
    allowed_patience = 5
    best_score = float("-inf")
    patience = 0

    model = Seq2seqLSTM(
        d_model=d_model,
        n_encoder=3,
        n_decoder=3,
        dropout=dropout,
        vocab=vocab
    ).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.98))

    while True:
        train(epoch, model, train_dataloader, optim)
        # val scores
        scores = evaluate_metrics(epoch, model, dev_dataloader)
        print(f"Dev scores: {scores}")
        score = scores[score_name]

        is_the_best_model = score > best_score
        if is_the_best_model:
            best_score = score
            patience = 0
        else:
            patience += 1

        save_checkpoint({
            "epoch": epoch,
            "best_score": best_score,
            "patience": patience,
            "state_dict": model.state_dict(),
            "optimizer": optim.state_dict()
        }, checkpoint_path)

        if is_the_best_model:
            copyfile(
                os.path.join(checkpoint_path, "last_model.pth"),
                os.path.join(checkpoint_path, "best_model.pth")
            )

        if patience >= allowed_patience:
            break

        epoch += 1

    best_path = os.path.join(checkpoint_path, "best_model.pth")
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    scores = evaluate_metrics(checkpoint["epoch"], model, test_dataloader)
    print(f"Test scores: {scores}")


if __name__ == "__main__":
    main(
        d_model=256,
        dropout=0.1,
        train_path="./Lab4/dataset/small-train.json",
        dev_path="./Lab4/dataset/small-dev.json",
        test_path="./Lab4/dataset/small-test.json"
    )
