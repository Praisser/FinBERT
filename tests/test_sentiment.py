"""Headline scoring with a stand-in for FinBERT."""

from types import SimpleNamespace

import torch

from stockpred import sentiment
from stockpred.sentiment import score_headlines  # the real function: conftest replaces the module's


def test_scores_stay_with_their_headlines(monkeypatch):
    """Headlines are scored in order of length, but must come back in the order given."""

    def tokenizer(batch, **kwargs):
        return {"lengths": torch.tensor([float(len(text)) for text in batch])}

    class Model:
        config = SimpleNamespace(id2label={0: "Positive", 1: "Negative", 2: "Neutral"}, num_labels=3)

        def __call__(self, lengths):
            return SimpleNamespace(logits=torch.stack([lengths, -lengths, torch.zeros_like(lengths)], dim=1) / 10)

    monkeypatch.setattr(sentiment, "_load_finbert", lambda: (tokenizer, Model()))
    headlines = ["x" * n for n in [9, 2, 7, 1, 5]]
    scores = score_headlines(headlines, batch_size=2)
    assert list(scores.index) == [0, 1, 2, 3, 4]
    assert scores["positive"].rank().tolist() == [5, 2, 4, 1, 3]
    assert set(scores["label"]) == {"positive"}
