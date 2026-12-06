import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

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
        self.n_decoder = n_decoder

        self.src_embedding = nn.Embedding(
            vocab.total_src_tokens, d_model, padding_idx=vocab.pad_idx
        )

        self.encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_encoder,
            batch_first=True,
            dropout=dropout if n_encoder > 1 else 0.0
        )

        self.tgt_embedding = nn.Embedding(
            vocab.total_tgt_tokens, d_model, padding_idx=vocab.pad_idx
        )

        self.decoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout if n_decoder > 1 else 0.0
        )

        self.W_a = nn.Linear(
            in_features=d_model,
            out_features=d_model,
            bias=False)

        self.attn_combine = nn.Linear(
            in_features=2 * d_model,
            out_features=d_model,
            bias=False
        )

        self.output_head = nn.Linear(
            d_model,
            vocab.total_tgt_tokens
        )

        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def encode(self, x: torch.Tensor):
        src_mask = x != self.vocab.pad_idx
        src_lengths = src_mask.sum(dim=1).cpu()

        packed_x = pack_padded_sequence(
            self.src_embedding(x),
            src_lengths,
            batch_first=True,
            enforce_sorted=False
        )

        packed_outputs, (h_n, c_n) = self.encoder(packed_x)
        enc_outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=x.size(1)
        )
        dec_state = (h_n.contiguous(), c_n.contiguous())
        return enc_outputs, src_mask, dec_state

    def aligning(
        self,
        dec_outputs: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_mask: torch.Tensor
    ) -> torch.Tensor:
        projected_keys = self.W_a(enc_outputs)
        scores = torch.bmm(
            dec_outputs,
            projected_keys.transpose(1, 2)
        )
        scores = scores.masked_fill(~src_mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(weights, enc_outputs)

    def decode(
        self,
        input_ids: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_mask: torch.Tensor,
        dec_state: tuple
    ):
        dec_outputs, dec_state = self.decoder(self.tgt_embedding(input_ids), dec_state)
        context = self.aligning(dec_outputs, enc_outputs, src_mask)
        combined = torch.cat([context, dec_outputs], dim=-1)
        attn_output = torch.tanh(self.attn_combine(combined))
        return self.output_head(attn_output), dec_state

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        enc_outputs, src_mask, dec_state = self.encode(x)
        logits, _ = self.decode(y[:, :-1], enc_outputs, src_mask, dec_state)
        targets = y[:, 1:]
        return self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), targets.reshape(-1))

    @torch.no_grad()
    def predict(self, x: torch.Tensor, max_len: int = 100) -> torch.Tensor:
        self.eval()
        enc_outputs, src_mask, dec_state = self.encode(x)
        input_ids = x.new_full((x.size(0), 1), self.vocab.bos_idx)
        finished = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
        outputs = []

        for _ in range(max_len):
            logits, dec_state = self.decode(input_ids, enc_outputs, src_mask, dec_state)
            next_token = logits[:, -1].argmax(dim=-1)
            next_token = next_token.masked_fill(finished, self.vocab.pad_idx)
            input_ids = next_token.unsqueeze(1)
            outputs.append(input_ids)

            finished = finished | (next_token == self.vocab.eos_idx)
            if finished.all():
                break

        return torch.cat(outputs, dim=1)
