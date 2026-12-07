import pytest

from labkit.train import Collator


def test_compact_logits_preserve_shifted_mask_and_loss():
    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, head_dim=8)
    model = Qwen3ForCausalLM(config).eval()
    examples = [
        {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
        {"input_ids": [5, 6, 7], "labels": [-100, 6, -100]},
    ]
    full = Collator(0)(examples)
    compact = Collator(0, supervised_logits_only=True)(examples)
    assert compact["logits_to_keep"].tolist() == [[False, True, True, False], [True, False, False, False]]
    assert compact["shift_labels"].tolist() == [3, 4, 6]
    for key, tensor in full.items():
        assert torch.equal(tensor, compact[key])
    norm = {"num_items_in_batch": 5}
    full_loss = model(**full, **norm).loss
    compact_loss = model(**compact, **norm).loss
    torch.testing.assert_close(full_loss, compact_loss)
    weights = model.model.layers[0].self_attn.q_proj.weight
    torch.testing.assert_close(torch.autograd.grad(full_loss, weights)[0], torch.autograd.grad(compact_loss, weights)[0])
