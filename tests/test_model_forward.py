import unittest

import torch

from model.model import StackHelloMindConfig, MiniMindForCausalLM


class TestMiniMindForward(unittest.TestCase):
    def test_forward_shapes_with_cache(self):
        config = StackHelloMindConfig(
            vocab_size=128,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            max_position_embeddings=128,
            dropout=0.0,
            flash_attention=False,
        )
        model = MiniMindForCausalLM(config)
        model.eval()

        input_ids = torch.randint(0, config.vocab_size, (2, 8))
        attention_mask = torch.ones_like(input_ids)
        output = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)

        self.assertEqual(output.logits.shape, (2, 8, config.vocab_size))
        self.assertEqual(len(output.past_key_values), config.num_hidden_layers)
        past_k, past_v = output.past_key_values[0]
        self.assertEqual(past_k.shape[1], 8)
        self.assertEqual(past_v.shape[1], 8)

        next_ids = torch.randint(0, config.vocab_size, (2, 1))
        next_mask = torch.ones_like(next_ids)
        next_output = model(
            input_ids=next_ids,
            attention_mask=next_mask,
            past_key_values=output.past_key_values,
            use_cache=True,
        )
        self.assertEqual(next_output.logits.shape, (2, 1, config.vocab_size))


if __name__ == "__main__":
    unittest.main()
