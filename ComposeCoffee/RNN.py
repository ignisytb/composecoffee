import torch
import torch.nn as nn
import torch.nn.functional as F

from params import *

class SimpleSeq2Seq(nn.Module):
    def __init__(
        self,
        src_size,
        tgt_size,
        embed_dim=256,
        hidden_dim=512
    ):
        super().__init__()

        self.embedding_src = nn.Embedding(src_size, embed_dim)
        self.encoder = nn.RNN(embed_dim, hidden_dim, batch_first=True)

        self.embedding_tgt = nn.Embedding(tgt_size, embed_dim)
        self.decoder = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, tgt_size)
    
    def forward(self, src, tgt, teacher_forcing=True):
        src_embed = self.embedding_src(src)
        _, hidden = self.encoder(src_embed)

        tgt_embed = self.embedding_tgt(tgt)
        outputs, _ = self.decoder(tgt_embed, hidden)

        logits = self.output(outputs)
        return logits

if __name__=="__main__":
    vocab_size = tokenizer.vocab_size
    model = SimpleSeq2Seq(vocab_size, vocab_size)