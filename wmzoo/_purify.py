"""Image reconstructions with an already loaded WMZoo diffusion backbone."""

import torch


@torch.no_grad()
def reconstruct(image, rng, sd, steps, total_steps, prompt):
    if any(dim % sd.vae_scale for dim in image.shape[:2]):
        raise ValueError("Image dimensions must be multiples of the VAE scale")
    z = sd.encode(image, size=image.shape[:2])
    if steps:
        # A private scheduler avoids changing the timestep state of other loaded methods.
        scheduler = type(sd.scheduler).from_config(sd.scheduler.config)
        scheduler.set_timesteps(total_steps, device=sd.device)
        times = scheduler.timesteps[-steps:]
        noise = sd.randn(int(rng.integers(2**32)), *image.shape[:2])
        z = scheduler.add_noise(z, noise, times[:1])
        conditioning = sd.embed_text(prompt)
        for t in times:
            eps = sd.unet(scheduler.scale_model_input(z, t), t, encoder_hidden_states=conditioning).sample
            z = scheduler.step(eps, t, z).prev_sample
    return sd.latents_to_uint8(z)
