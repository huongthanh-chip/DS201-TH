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

        # Bahdanau score: v_a(tanh(W_a(query) + U_a(key))).
        self.W_a = nn.Linear(d_model, d_model, bias=False)
        self.U_a = nn.Linear(d_model, d_model, bias=False)
        self.v_a = nn.Linear(d_model, 1, bias=False)

        # Đầu vào decoder gồm embedding và context.
        self.decoder = nn.LSTM(
            input_size=2 * d_model,
            hidden_size=d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout if n_decoder > 1 else 0.0,
            bidirectional=False
        )

        self.output_head = nn.Linear(
            in_features=2 * d_model,
            out_features=vocab.total_tgt_tokens
        )
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def encode(self, x: torch.Tensor):
        src_mask = x != self.vocab.pad_idx
        src_lengths = src_mask.sum(dim=1).cpu()
        embedded_x = self.src_embedding(x)

        # Lấy trạng thái cuối tại token thật cuối cùng của mỗi câu.
        packed_x = pack_padded_sequence(
            embedded_x, src_lengths, batch_first=True, enforce_sorted=False
        )
        packed_outputs, (h_n, c_n) = self.encoder(packed_x)
        enc_outputs, _ = pad_packed_sequence(
            packed_outputs, batch_first=True, total_length=x.size(1)
        )

        dec_state = (h_n[:self.n_decoder].contiguous(), c_n[:self.n_decoder].contiguous())
        return enc_outputs, src_mask, dec_state

    def aligning(self, query: torch.Tensor, enc_outputs: torch.Tensor, src_mask: torch.Tensor):
        proj_query = self.W_a(query).unsqueeze(1)
        proj_keys = self.U_a(enc_outputs)

        scores = self.v_a(torch.tanh(proj_query + proj_keys)).squeeze(-1)
        scores = scores.masked_fill(~src_mask, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1).unsqueeze(1)
        return torch.bmm(attn_weights, enc_outputs)

    def forward_step(
        self,
        input_ids: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_mask: torch.Tensor,
        dec_state: tuple
    ):
        dec_h, _ = dec_state
        embedded_input = self.tgt_embedding(input_ids)
        context = self.aligning(dec_h[-1], enc_outputs, src_mask)
        rnn_input = torch.cat([embedded_input, context], dim=-1)
        output, dec_state = self.decoder(rnn_input, dec_state)

        out_features = torch.cat([output[:, -1], context.squeeze(1)], dim=-1)
        return self.output_head(out_features), dec_state

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        enc_outputs, src_mask, dec_state = self.encode(x)
        if (y[:, 0] == self.vocab.bos_idx).all():
            dec_inputs = y[:, :-1]
            targets = y[:, 1:]
        else:
            bos = y.new_full((y.size(0), 1), self.vocab.bos_idx)
            dec_inputs = torch.cat([bos, y[:, :-1]], dim=1)
            targets = y

        tgt_len = dec_inputs.size(1)
        logits = []
        for ith in range(tgt_len):
            y_ith = dec_inputs[:, ith].unsqueeze(-1)
            logit, dec_state = self.forward_step(y_ith, enc_outputs, src_mask, dec_state)
            logits.append(logit)

        logits = torch.stack(logits, dim=1)
        return self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), targets.reshape(-1))

    @torch.no_grad()
    def predict(self, x: torch.Tensor, max_len: int = 100) -> torch.Tensor:
        self.eval()
        enc_outputs, src_mask, dec_state = self.encode(x)
        bs = x.size(0)

        y_ith = torch.full((bs, 1), self.vocab.bos_idx, dtype=torch.long, device=x.device)
        finished = torch.zeros(bs, dtype=torch.bool, device=x.device)
        outputs = []

        for _ in range(max_len):
            logit, dec_state = self.forward_step(y_ith, enc_outputs, src_mask, dec_state)
            next_token = logit.argmax(dim=-1)
            next_token = next_token.masked_fill(finished, self.vocab.pad_idx)
            outputs.append(next_token.unsqueeze(-1))

            finished = finished | (next_token == self.vocab.eos_idx)
            if finished.all():
                break

            y_ith = next_token.unsqueeze(-1)

        return torch.cat(outputs, dim=-1)  # (bs, pred_len)
