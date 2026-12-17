import torch

from songgen.cover.performance import Attack, performance_track
from songgen.cover.tab_sequence import decode_paths, sequence_nll


def test_decoder_respects_playable_positions_and_ignores_padding():
    nodes = torch.full((2, 3, 6), -10000.0)
    nodes[:, 0, 1:3] = torch.tensor([1.0, 0.0])
    nodes[:, 1, 1:3] = torch.tensor([1.0, 3.0])
    nodes[:, 2, 1:3] = torch.tensor([4.0, 0.0])
    transitions = torch.eye(6).expand(2, 2, 6, 6) * 3
    lengths = torch.tensor([2, 3])
    assignment = decode_paths(nodes, transitions, lengths)
    assert assignment[0, :2].tolist() == [2, 2]
    assert assignment[1].tolist() == [1, 1, 1]

    truth = torch.tensor([[2, 2, 0], [1, 1, 1]])
    mask = torch.arange(3)[None, :] < lengths[:, None]
    loss = sequence_nll(nodes, transitions, truth, mask)
    assert torch.isfinite(loss) and 0 < loss < 1


def test_same_string_step_keeps_one_attack_but_string_change_repicks():
    notes = [Attack(0, 114, 60, 90, 3), Attack(120, 230, 62, 82, 3),
             Attack(240, 356, 63, 85, 2)]
    track = performance_track("lead", 10, 30, 64, notes, 480, expression_ticks=480)
    assert [event.note for event in track if event.type == "note_on"] == [60, 63]
    assert 8191 in [event.pitch for event in track if event.type == "pitchwheel"]
