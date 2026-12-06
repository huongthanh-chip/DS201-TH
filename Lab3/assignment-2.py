import os 
import torch
from torch import optim
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from tqdm import tqdm
import numpy as np

from Lab3.data_utils.uit_vsfc import UIT_VSFC, Vocab, collate_fn
from Lab3.model.classifiers.gru import GruModel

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
            logits = model(input_ids, lengths)      # (bs, n_labels)
            loss = loss_fn(logits, labels)
            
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
        epoch: int
    ) -> float:
    model.eval()

    gts = []        # ground truths 
    pds = []        # predictions 
    with tqdm(dataloader, desc=f"Epoch {epoch} - Evaluating") as pbar:
        for item in pbar:
            input_ids = item["input_ids"].to(device)
            lengths = item["lengths"]
            labels = item["label"].to(device) # (bs, )
            
            logits: torch.Tensor = model(input_ids, lengths)
            predicted_labels = logits.argmax(dim=-1) # (bs, )

            gts.extend(labels.tolist())
            pds.extend(predicted_labels.tolist())
    
    f1 = f1_score(gts, pds, average="macro", zero_division=0)
    print(f"F1: {f1}")
    return f1

if __name__ == "__main__":
    
    print("Loading vocab ...")
    vocab = Vocab(
        train_path="D:/Documents/DS201 - TH/Lab3/datasets/UIT-VSFC/UIT-VSFC-train.json",
        label_key="topic"
    )

    print("Creating datasets ...")
    train_dataset = UIT_VSFC(
        path="D:/Documents/DS201 - TH/Lab3/datasets/UIT-VSFC/UIT-VSFC-train.json",
        vocab=vocab
    )
    dev_dataset = UIT_VSFC(
        path="D:/Documents/DS201 - TH/Lab3/datasets/UIT-VSFC/UIT-VSFC-dev.json",
        vocab=vocab
    )
    test_dataset = UIT_VSFC(
        path="D:/Documents/DS201 - TH/Lab3/datasets/UIT-VSFC/UIT-VSFC-test.json",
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
    model = GruModel(
        vocab_size=vocab.len,
        hidden_size=256,
        n_layer=5,
        n_labels=vocab.n_labels,
        padding_idx=vocab.pad_idx
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss().to(device)

    checkpoint_path = "D:/Documents/DS201 - TH/Lab3/checkpoints/assignment-2/best_model.pth"
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    epoch = 0
    best_epoch = 0
    best_f1 = -1.0
    patience = 0
    while True:
        epoch += 1
        train(model, train_dataloader, epoch, loss_fn, optimizer)
        f1 = evaluate(model, dev_dataloader, epoch)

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
    test_f1 = evaluate(model, test_dataloader, best_epoch)
    print(f"F1-score on test set: {test_f1}")
    print(f"Best checkpoint: {checkpoint_path}")
