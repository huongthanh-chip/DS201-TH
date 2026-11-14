import os 
import torch
from torch import optim
from torch import nn
from torch.utils.data import DataLoader
from seqeval.metrics import f1_score as entity_f1_score

from tqdm import tqdm
import numpy as np

from data_utils.phoner import PhoNER, Vocab, collate_fn
from model.classifiers.bilstm import LstmModel

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

def train(
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        epoch: int,
        loss_fn: torch.nn.Module,
        optimizer: torch.optim.Optimizer
    ):

    running_loss = []
    model.train()

    with tqdm(dataloader, desc=f"Epoch {epoch} - Training") as pbar:
        for item in pbar:
            input_ids = item["input_ids"].to(device)
            lengths = item["lengths"]
            labels = item["label"].to(device)
            
            # forward pass
            logits = model(input_ids, lengths)      # logits: (bs, max_len, n_labels)
            loss = loss_fn(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1)
            )
            
            # backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss.append(loss.item())
            pbar.set_postfix({
                "loss": np.array(running_loss).mean()
            })
    return float(np.mean(running_loss))

@torch.no_grad()
def evaluate(
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        vocab: Vocab,
        epoch: int
    ) -> float:
    model.eval()

    gts = []        # ground truths 
    pds = []        # predictions 
    with tqdm(dataloader, desc=f"Epoch {epoch} - Evaluating") as pbar:
        for item in pbar:
            input_ids = item["input_ids"].to(device)
            lengths = item["lengths"]
            labels = item["label"].to(device) # (bs, max_len)
            
            logits = model(input_ids, lengths) # (bs, max_len, n_labels)

            predicted_labels = logits.argmax(dim=-1) # predicted_labels: (bs, max_len)

            gold_batch = labels.cpu().tolist()
            pred_batch = predicted_labels.cpu().tolist()

            for gold_seq, pred_seq in zip(gold_batch, pred_batch):
                gold_tags = []
                pred_tags = []

                for gold_id, pred_id in zip(gold_seq, pred_seq):

                    if gold_id == -100:
                        continue

                    gold_tags.append(vocab.i2l[gold_id])
                    pred_tags.append(vocab.i2l[pred_id])

                gts.append(gold_tags)
                pds.append(pred_tags)
    
    f1 = entity_f1_score(gts, pds, zero_division=0)
    print(f"Entity-level F1: {f1:.4f}")
    return float(f1)

if __name__ == "__main__":
    
    print("Loading vocab ...")
    vocab = Vocab(
        train_path="D:/Documents/DS201 - TH/Lab3/datasets/PhoNER/train_word.conll"
    )

    print("Creating datasets ...")
    train_dataset = PhoNER(
        path="D:/Documents/DS201 - TH/Lab3/datasets/PhoNER/train_word.conll",
        vocab=vocab
    )
    dev_dataset = PhoNER(
        path="D:/Documents/DS201 - TH/Lab3/datasets/PhoNER/dev_word.conll",
        vocab=vocab
    )
    test_dataset = PhoNER(
        path="D:/Documents/DS201 - TH/Lab3/datasets/PhoNER/test_word.conll",
        vocab=vocab
    )

    print("Creating dataloaders ...")
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size = 32,
        shuffle=True,
        collate_fn=collate_fn
    )
    dev_dataloader = DataLoader(
        dataset=dev_dataset,
        batch_size = 32,
        shuffle=False,
        collate_fn=collate_fn
    )
    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size = 32,
        shuffle=False,
        collate_fn=collate_fn
    )

    print("Initializing model and utilities ...")
    model = LstmModel(
        vocab_size=vocab.len,
        hidden_size=256,
        n_layer=5,
        n_labels=vocab.n_labels,
        padding_idx=vocab.pad_idx
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    checkpoint_path = "D:/Documents/DS201 - TH/Lab3/checkpoints/assignment-3/best_model.pth"
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    epoch = 0
    best_epoch = 0
    best_f1 = -1.0
    patience = 0
    while True:
        epoch += 1
        train(model, train_dataloader, epoch, loss_fn, optimizer)
        f1 = evaluate(model, dev_dataloader, vocab, epoch)

        if f1 > best_f1:
            best_f1 = f1
            best_epoch = epoch
            patience = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved checkpoint: epoch {best_epoch}, dev F1={best_f1:.4f}")
        else:
            patience += 1

        if patience == 5:
            print("Patience reached! Training completed")
            break
    
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    print(f"Best epoch: {best_epoch}, dev F1={best_f1:.4f}")
    test_f1 = evaluate(model, test_dataloader, vocab, best_epoch)
    print(f"F1-score on test set: {test_f1}")
    print(f"Best checkpoint: {checkpoint_path}")
