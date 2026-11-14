import torch
from torch import nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)

class LstmModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        n_layer: int,
        n_labels: int,
        padding_idx: int = 0,
        dropout: float = 0.2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=hidden_size,
            padding_idx=padding_idx
        )

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=n_layer,
            batch_first=True,
            dropout=dropout if n_layer > 1 else 0.0,
            bidirectional=True # BiLSTM
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            in_features=hidden_size * 2,
            out_features=n_labels
        )

    def forward(
        self,
        inputs: torch.Tensor,
        lengths: torch.Tensor
    ):
        """
        inputs: (bs, max_len)
        lengths: (bs,)
        output: logits (bs, max_len, n_labels)
        """

        max_len = int(lengths.max().item())

        # (bs, max_len) -> (bs, max_len, hidden_size (256))
        embedded_feats = self.embedding(inputs)

        packed = pack_padded_sequence(
            embedded_feats,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, _ = self.lstm(packed)

        outputs, _ = pad_packed_sequence(
            packed_output, 
            batch_first=True,
            total_length=max_len
        ) # -> (bs, max_len, 2 * hidden_size (512))

        outputs = self.dropout(outputs)

        logits = self.classifier(outputs) # -> (bs, max_len, n_labels)

        return logits
