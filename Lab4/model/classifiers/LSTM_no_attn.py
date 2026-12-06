import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from Lab4.data_utils.vocab import Vocab


class Seq2seqLSTM(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_encoder: int,
        n_decoder: int,
        dropout: float,
        vocab: Vocab
    ):
        super().__init__()

        self.vocab = vocab

        self.src_embedding = nn.Embedding(
            num_embeddings=vocab.total_src_tokens,
            embedding_dim=d_model,
            padding_idx=vocab.pad_idx
        )

        self.encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_encoder,
            batch_first=True,
            dropout=dropout if n_encoder > 1 else 0.0,
            bidirectional=False
        )

        self.tgt_embedding = nn.Embedding(
            num_embeddings=vocab.total_tgt_tokens,
            embedding_dim=d_model,
            padding_idx=vocab.pad_idx
        )

        self.decoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout if n_decoder > 1 else 0.0,
            bidirectional=False
        )

        self.output_head = nn.Linear(
            in_features=d_model,
            out_features=vocab.total_tgt_tokens
        )
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def encode(self, x: torch.Tensor):
        src_lengths = (x != self.vocab.pad_idx).sum(dim=1).cpu()
        embedded_x = self.src_embedding(x)

        packed_x = pack_padded_sequence(
            embedded_x,
            src_lengths,
            batch_first=True,
            enforce_sorted=False
        )
        _, dec_state = self.encoder(packed_x)
        return dec_state

    def forward_step(
        self,
        input_ids: torch.Tensor,
        dec_state: tuple
    ):
        embedded_input = self.tgt_embedding(input_ids)
        output, dec_state = self.decoder(embedded_input, dec_state)
        logits = self.output_head(output[:, -1])
        return logits, dec_state

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dec_state = self.encode(x)
        if (y[:, 0] == self.vocab.bos_idx).all():
            dec_inputs = y[:, :-1]
            targets = y[:, 1:]
        else:
            bos = y.new_full((y.size(0), 1), self.vocab.bos_idx)
            dec_inputs = torch.cat([bos, y[:, :-1]], dim=1)
            targets = y

        outputs, _ = self.decoder(self.tgt_embedding(dec_inputs), dec_state)
        logits = self.output_head(outputs)
        return self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), targets.reshape(-1))

    @torch.no_grad()
    def predict(self, x: torch.Tensor, max_len: int = 100) -> torch.Tensor:
        self.eval()
        dec_state = self.encode(x)
        bs = x.size(0)

        y_ith = torch.full((bs, 1), self.vocab.bos_idx, dtype=torch.long, device=x.device)
        finished = torch.zeros(bs, dtype=torch.bool, device=x.device)
        outputs = []

        for _ in range(max_len):
            logit, dec_state = self.forward_step(y_ith, dec_state)
            next_token = logit.argmax(dim=-1)
            next_token = next_token.masked_fill(finished, self.vocab.pad_idx)
            outputs.append(next_token.unsqueeze(-1))

            finished = finished | (next_token == self.vocab.eos_idx)
            if finished.all():
                break

            y_ith = next_token.unsqueeze(-1)

        return torch.cat(outputs, dim=-1)  # (bs, pred_len)
