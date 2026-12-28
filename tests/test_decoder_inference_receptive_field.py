"""Native controls for the actual autoregressive inference path."""
import importlib.util
import random
import statistics
import time
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional learning dependencies not installed")
class DecoderInferenceReceptiveFieldTests(unittest.TestCase):
    def test_autoregressive_output_and_projection_work(self):
        import torch
        from graphite_field.net import (BINS, COARSE, FEATURES, FIELDS, PAD, WINDOWS,
                                        WindowDecoder, infer_batch)

        def full_prefix_reference(decoder, context, layer, cap, rng=None):
            # Literal old inference: compute all prefix logits and keep only the last.
            tokens = torch.full((len(layer), 1, FIELDS), PAD, dtype=torch.long)
            result = [[] for _ in layer]
            ended = [False] * len(layer)
            for step in range(cap):
                output, stop = decoder(context, layer, tokens)
                values = output[:, -1].argmax(dim=-1)
                for item in range(len(layer)):
                    if stop[item, -1].item() > .40 and step >= (7 if layer[item] == 0 else 5):
                        ended[item] = True
                    if not ended[item]:
                        row = values[item].tolist()
                        if rng is not None:
                            for field in (10, 11):
                                choices = output[item, -1, field].topk(3).indices.tolist()
                                row[field] = rng.choices(choices, [8, 2, 1])[0]
                        result[item].append(row)
                if all(ended):
                    break
                tokens = torch.cat((tokens, values[:, None]), dim=1)
            return result

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.inference_mode():
                for local in (False, True):
                    torch.manual_seed(483)
                    model = WindowDecoder(local).eval()
                    # Disable early stop to cover every position at the actual model limit.
                    model.end.weight.zero_()
                    model.end.bias.fill_(-10)
                    context = torch.randn(4, FEATURES + COARSE * COARSE)
                    layer = torch.tensor([0, 1, 2, 0])
                    projected = []
                    hook = model.head.register_forward_pre_hook(
                        lambda _module, args: projected.append(args[0].shape[1]))
                    try:
                        expected = full_prefix_reference(model, context, layer, WINDOWS, random.Random(9))
                        self.assertEqual(sum(projected), WINDOWS * (WINDOWS + 1) // 2)
                        projected.clear()
                        actual = infer_batch(model, context, layer, WINDOWS, random.Random(9))
                        self.assertEqual(actual, expected)
                        self.assertEqual(projected, [1] * WINDOWS,
                                         "inference should project only the emitted last position")
                    finally:
                        hook.remove()
                    # Actual host timing, not a test threshold; compare interleaved runs.
                    old, new = [], []
                    for i in range(3):
                        calls = [(old, full_prefix_reference), (new, infer_batch)]
                        for bucket, call in (calls if i % 2 == 0 else reversed(calls)):
                            start = time.perf_counter_ns()
                            rows = call(model, context, layer, WINDOWS, random.Random(9))
                            bucket.append((time.perf_counter_ns() - start) / 1e6)
                            self.assertEqual(rows, expected)
                    print(f"decoder-local={local} batch=4 cap={WINDOWS} "
                          f"reference-ms={statistics.median(old):.3f} "
                          f"last-position-ms={statistics.median(new):.3f}", flush=True)
        finally:
            torch.set_num_threads(previous_threads)

    def test_final_logits_preserve_absolute_positions_and_causal_radius(self):
        import torch
        from graphite_field.net import COARSE, FEATURES, FIELDS, PAD, WINDOWS, WindowDecoder

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.inference_mode():
                for seed in (112, 433, 725):
                    for local in (False, True):
                        torch.manual_seed(seed)
                        model = WindowDecoder(local).eval()
                        context = torch.randn(3, FEATURES + COARSE * COARSE)
                        layer = torch.tensor([0, 1, 2])
                        prefix = torch.randint(PAD + 1, (3, WINDOWS, FIELDS))
                        prefix[:, 0] = PAD
                        for length in range(1, WINDOWS + 1):
                            full, end = model(context, layer, prefix[:, :length])
                            actual, stop = model.forward_last(context, layer, prefix[:, :length])
                            torch.testing.assert_close(actual, full[:, -1:], rtol=1e-5, atol=3e-6)
                            torch.testing.assert_close(stop, end[:, -1:], rtol=1e-5, atol=3e-6)
                            self.assertTrue(torch.equal(actual.argmax(-1), full[:, -1:].argmax(-1)))
                            self.assertTrue(torch.equal(stop > .40, end[:, -1:] > .40))
        finally:
            torch.set_num_threads(threads)
