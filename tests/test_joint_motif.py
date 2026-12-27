import torch

from songgen.cover.joint_motif import JointMotif, develop


def test_joint_motif_chooses_onsets_and_stays_inside_vocal_gap():
    model = JointMotif()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.onset[-1].bias[7] = 8.0
        model.pitch.layers[-1].bias[14] = 8.0
    harmony = [{"root": 0, "intervals": (0, 4, 7)}] * 8
    output = develop({"joint_weights": model.state_dict()}, [60, 62, 64, 60], [0, 8, 16, 24], 64, harmony)
    assert [onset for onset,_ in output] == [32, 40, 48, 56]
    assert len(output) == 4
    assert output[-1][1] % 12 in {0, 4, 7}
