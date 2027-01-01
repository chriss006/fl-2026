import unittest

import torch

from communication import Int4MessageCodec, TorchMessageCodec


class Int4Tests(unittest.TestCase):
    def test_packing_and_error_bound(self):
        codec = Int4MessageCodec()
        model = {'odd': torch.linspace(-1, 1, 15), 'zero': torch.zeros(2, 3),
                 'matrix': torch.linspace(-3, 3, 100).reshape(10, 10)}
        payload = codec.encode({'model': model, 'num_examples': 350})
        wire = TorchMessageCodec().decode(payload)
        decoded = codec.decode(payload)
        self.assertEqual(decoded['num_examples'], 350)
        for key, x in model.items():
            data, scale, shape = wire['model'][key]
            self.assertEqual(data.dtype, torch.uint8)
            self.assertEqual(data.numel(), (x.numel() + 1) // 2)
            torch.testing.assert_close(decoded['model'][key], x, rtol=0, atol=scale.item()/2 + 1e-6)
