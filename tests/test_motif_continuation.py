import torch

from songgen.cover.motif_continuation import develop


def test_retrieved_ending_keeps_phrase_rhythm_and_resolves():
    model = {
        "reference": torch.tensor([[-5., -2., 0.]]),
        "reference_scale": torch.ones(3),
        "endings": torch.tensor([[2, 2, 3, 0]]),
        "rhythm": torch.tensor([[0., 2., 3., 12.]]),
        "neighbors": 1,
    }
    harmony = [{"root": 0, "intervals": (0, 4, 7)}]*8
    result = develop(model, [60, 55, 53, 53], [32, 40, 48, 56], harmony)
    assert result == [(32, 55), (36, 57), (39, 60), (56, 60)]
