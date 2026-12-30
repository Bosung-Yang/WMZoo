"""Optional local integration test. No pretrained weights or network access."""

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import wmzoo


def save_tiny_pipeline(folder):
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    vocab = folder / "vocab.json"
    merges = folder / "merges.txt"
    vocab.write_text('{"<|startoftext|>": 0, "<|endoftext|>": 1}')
    merges.write_text("#version: 0.2\n")
    tokenizer = CLIPTokenizer(str(vocab), str(merges), model_max_length=8)
    text_encoder = CLIPTextModel(CLIPTextConfig(
        vocab_size=2, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=8,
        bos_token_id=0, eos_token_id=1, pad_token_id=1,
    ))
    vae = AutoencoderKL(
        block_out_channels=(16, 16), norm_num_groups=4,
        down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
    )
    unet = UNet2DConditionModel(
        sample_size=16, in_channels=4, out_channels=4, layers_per_block=1,
        down_block_types=("CrossAttnDownBlock2D",), up_block_types=("CrossAttnUpBlock2D",),
        block_out_channels=(16,), norm_num_groups=4, cross_attention_dim=16, attention_head_dim=4,
    )
    pipe = StableDiffusionPipeline(
        vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
        scheduler=DDIMScheduler(steps_offset=1, clip_sample=False),
        safety_checker=None, feature_extractor=None, requires_safety_checker=False,
    )
    pipe.save_pretrained(folder)


@unittest.skipUnless(os.getenv("WMZOO_TEST_SD"), "Set WMZOO_TEST_SD=1 with the sd extra")
class DiffusionTests(unittest.TestCase):
    def test_shared_backbone_and_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_tiny_pipeline(Path(tmp))
            options = dict(model_id=tmp, height=32, width=32, steps=2, inv_steps=2, device="cpu")
            tree = wmzoo.load("treering", w_radius=4, **options)
            shading = wmzoo.load("gaussian_shading", hw=4, **options)
            self.assertIs(tree.sd, shading.sd)
            for model in (tree, shading):
                msg = model.random_message(1)
                marked, clean = model.generate("test", seed=5, msg=msg)
                self.assertEqual(marked.shape, (32, 32, 3))
                self.assertEqual(marked.dtype, np.uint8)
                self.assertFalse(np.array_equal(marked, clean))
                for op in ("vae", "regeneration"):
                    a = wmzoo.attack(marked, op, backbone=model.sd, seed=4)
                    self.assertEqual(a.shape, marked.shape)
                    np.testing.assert_array_equal(a, wmzoo.attack(marked, op, backbone=model.sd, seed=4))
                result = model.detect(marked)
                if model.nbits:
                    self.assertEqual(result.bits.shape, msg.shape)
                    self.assertTrue(np.isfinite(result.soft).all())
                else:
                    self.assertTrue(np.isfinite(result.score))
                    self.assertIsNone(result.bits)
