"""
Detect the WIND inpainting watermark in an image, given only its path and the key file.

    python inpainting.py --online --save_watermarked_imgs True     # writes images and keys_<mask size>.pt
    python detect_inpainting.py --image path/to/image.png --keys inpaint_runs/<run>/keys_0.1.pt

The image is inverted to its initial noise with DDIM through the same inpainting model. The conditioning
(mask and masked image) is rebuilt from the image itself, so the original image is not needed. The recovered
noise is compared, by cosine similarity inside the mask, with every noise in the key file.
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline
from PIL import Image


def center_mask(frac, size=512):
    """The centered square mask used by InpaintWatermarker, in pixels."""
    side = int(size * frac)
    start = (size - side) // 2
    mask = torch.zeros(1, 1, size, size)
    mask[:, :, start:start + side, start:start + side] = 1
    return mask


def to_latent_mask(mask):
    """Nearest-neighbour resize to 64x64, as in the diffusers inpainting pipeline."""
    return F.interpolate(mask, size=(mask.shape[-2] // 8, mask.shape[-1] // 8))


def to_tensor(image):
    return torch.from_numpy(np.array(image)).float().permute(2, 0, 1)[None] / 127.5 - 1


@torch.no_grad()
def invert(pipe, image, mask_size, num_steps=50):
    """DDIM inversion of an image in [-1, 1] with the 9-channel inpainting UNet and an empty prompt."""
    device, dtype = pipe.device, pipe.unet.dtype
    image = image.to(device, pipe.vae.dtype)
    mask = center_mask(mask_size).to(image)
    scale = pipe.vae.config.scaling_factor
    z = pipe.vae.encode(image).latent_dist.mode().float() * scale
    masked_z = pipe.vae.encode(image * (1 - mask)).latent_dist.mode().float() * scale
    mask = to_latent_mask(mask).float().expand(len(z), -1, -1, -1)

    ids = pipe.tokenizer([''], padding='max_length', max_length=pipe.tokenizer.model_max_length,
                         return_tensors='pt').input_ids.to(device)
    text = pipe.text_encoder(ids)[0].to(dtype).expand(len(z), -1, -1)

    pipe.scheduler.set_timesteps(num_steps)
    alphas = pipe.scheduler.alphas_cumprod
    stride = pipe.scheduler.config.num_train_timesteps // num_steps
    for t in reversed(pipe.scheduler.timesteps.tolist()):
        a_prev, a_t = alphas[max(t - stride, 0)].item(), alphas[t].item()
        eps = pipe.unet(torch.cat([z, mask, masked_z], dim=1).to(dtype), t, encoder_hidden_states=text).sample.float()
        x0 = (z - math.sqrt(1 - a_prev) * eps) / math.sqrt(a_prev)
        z = math.sqrt(a_t) * x0 + math.sqrt(1 - a_t) * eps
    return z


def match(z, noises, mask_size):
    """Best cosine similarity to any key inside the mask, its index, and the number of values compared."""
    mask = to_latent_mask(center_mask(mask_size)).bool().expand(1, z.shape[1], -1, -1)[0].to(z.device)
    query, keys = z[0][mask], noises.to(z.device).float()[:, mask]
    sims = F.cosine_similarity(query[None], keys, dim=1)
    return sims.max().item(), sims.argmax().item(), query.numel()


def p_value(similarity, dim, num_comparisons):
    """
    Chance that an unrelated image reaches this similarity in any of the comparisons. Its similarity to a
    random key is close to N(0, 1/dim). num_comparisons is the number of keys times the number of angles tried.
    """
    p_one = 0.5 * math.erfc(similarity * math.sqrt(dim / 2))
    return -math.expm1(num_comparisons * math.log1p(-p_one)) if p_one < 1 else 1.0


def detect(pipe, image, keys, angles=(0,), num_steps=50, batch_size=8):
    """Undo each candidate rotation, invert, and keep the best match over all angles and keys."""
    best = None
    angles = list(angles)
    for i in range(0, len(angles), batch_size):
        chunk = angles[i:i + batch_size]
        batch = torch.cat([to_tensor(image.rotate(-angle, Image.BILINEAR)) for angle in chunk])
        for angle, z in zip(chunk, invert(pipe, batch, keys['mask_size'], num_steps)):
            similarity, index, dim = match(z[None], keys['noises'], keys['mask_size'])
            if best is None or similarity > best['similarity']:
                best = dict(similarity=similarity, m=keys['m'][index], angle=angle, dim=dim)
    best['p_value'] = p_value(best['similarity'], best.pop('dim'), len(keys['m']) * len(angles))
    return best


def load_pipeline(model_id, device, dtype):
    scheduler = DPMSolverMultistepScheduler.from_pretrained(model_id, subfolder='scheduler')
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        model_id, scheduler=scheduler, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
    return pipe.to(device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Detect the WIND inpainting watermark from an image path')
    parser.add_argument('--image', required=True, nargs='+')
    parser.add_argument('--keys', required=True, help='keys_<mask size>.pt written by inpainting.py')
    parser.add_argument('--model_id', default='sd2-community/stable-diffusion-2-inpainting')
    parser.add_argument('--num_inference_steps', type=int, default=50)
    parser.add_argument('--search_rotation', action='store_true', help='also try every rotation in 2 degree steps')
    parser.add_argument('--threshold', type=float, default=1e-3, help='p-value below which the image is watermarked')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pipe = load_pipeline(args.model_id, device, torch.float16 if device == 'cuda' else torch.float32)
    keys = torch.load(args.keys, map_location='cpu', weights_only=True)

    angles = range(0, 360, 2) if args.search_rotation else (0,)

    for path in args.image:
        image = Image.open(path).convert('RGB').resize((512, 512), Image.BILINEAR)
        r = detect(pipe, image, keys, angles, args.num_inference_steps)
        print(f"{path}: watermarked={r['p_value'] < args.threshold}, noise id m={r['m']}, "
              f"similarity={r['similarity']:.3f}, p-value={r['p_value']:.1e}, angle={r['angle']}")
