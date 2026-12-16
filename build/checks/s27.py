import torch

from tiny_transformer.data import next_token_batch, split_ids
from tiny_transformer.tokenizer import ByteTokenizer

NAME = "S27  text to tensors: byte round-trip, shifted targets, held-out suffix"


def run():
    tokenizer = ByteTokenizer()
    for text in ["cat", "caf\u00e9", "line one\nline two"]:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text
    assert tokenizer.encode("cat") == [99, 97, 116]
    assert len(tokenizer.encode("caf\u00e9")) == 5

    ids = torch.tensor([4, 1, 7, 2, 9, 0], dtype=torch.long)
    train, val = split_ids(ids, 1 / 3)
    assert train.tolist() == [4, 1, 7, 2]
    assert val.tolist() == [9, 0]
    assert torch.equal(torch.cat((train, val)), ids)

    generator = torch.Generator().manual_seed(0)
    x, y = next_token_batch(ids, batch_size=2, block_size=3, generator=generator)
    assert tuple(x.shape) == (2, 3)
    assert tuple(y.shape) == (2, 3)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert not torch.equal(x, y)

    try:
        next_token_batch(ids, 1, 6, generator)
    except ValueError:
        pass
    else:
        raise AssertionError("a stream of exactly block_size tokens has no next target")

