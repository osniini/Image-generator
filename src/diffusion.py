import torch
import torch.nn.functional as F


class Diffusion:
    def __init__(self, timesteps=1000, device="cuda", image_size=128):
        self.T = timesteps
        self.device = device
        self.image_size = image_size
        
        # Noise schedule: how much noise to add at step t
        self.betas = torch.linspace(1e-4, 0.02, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0) # How many % of the original picture is left

    # Train the model to predict the noise added at a random timestep.
    def train_loss(self, model, x0, rgb):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=self.device, dtype=torch.long)
        noise = torch.randn_like(x0) # Gaussian noise

        alpha_bar = self.alphas_cumprod[t].reshape(B, 1, 1, 1)
        xt = torch.sqrt(alpha_bar) * x0 + torch.sqrt(1.0 - alpha_bar) * noise # x_t is the image with noise at step t

        # 15% chance to drop colors
        drop_mask = torch.rand(B, device=self.device) < 0.15
        pred_noise = model(xt, t, c=rgb, drop_mask=drop_mask) # Predict the noise in x_t

        return F.mse_loss(pred_noise, noise) # Calculate MSE loss between predicted noise and real noise

    @torch.no_grad()
    def sample(self, model, n_samples, rgb=None, steps=50, cfg_scale=2.5,
               initial_noise=None, step_callback=None):
        """Generate with DDIM; optional callback receives (timestep, x_t, pred_x0).

        The callback observes each model evaluation before the update and must
        not modify its tensor arguments.
        """
        if initial_noise is None:
            x = torch.randn(n_samples, 3, self.image_size, self.image_size, device=self.device)
        else:
            if initial_noise.shape != (n_samples, 3, self.image_size, self.image_size):
                raise ValueError("initial_noise must match [n_samples, 3, image_size, image_size]")
            x = initial_noise.to(self.device).clone()

        # DDIM sampling: progressively estimate the clean image.
        times = torch.linspace(0, self.T - 1, steps, dtype=torch.long, device=self.device)
        time_pairs = list(zip(times[:-1], times[1:]))

        for t_prev, t_curr in reversed(time_pairs):
            t = torch.full((n_samples,), t_curr, device=self.device, dtype=torch.long)
            eps = self._predict_eps_cfg(model, x, t, rgb, cfg_scale)

            alpha_curr = self.alphas_cumprod[t_curr]
            alpha_prev = self.alphas_cumprod[t_prev]

            pred_x0 = (x - torch.sqrt(1.0 - alpha_curr) * eps) / torch.sqrt(alpha_curr)
            pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)
            if step_callback is not None:
                step_callback(int(t_curr.item()), x, pred_x0)

            x = torch.sqrt(alpha_prev) * pred_x0 + torch.sqrt(1.0 - alpha_prev) * eps
        t = torch.zeros(n_samples, device=self.device, dtype=torch.long)
        eps = self._predict_eps_cfg(model, x, t, rgb, cfg_scale)
        alpha_bar = self.alphas_cumprod[0]
        pred_x0 = ((x - torch.sqrt(1.0 - alpha_bar) * eps)
                   / torch.sqrt(alpha_bar)).clamp(-1.0, 1.0)
        if step_callback is not None:
            step_callback(0, x, pred_x0)
        return pred_x0

    # Classifier-Free Guidance for rgb color adjustment
    def _predict_eps_cfg(self, model, x, t, rgb, cfg_scale):
        use_bf16 = x.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                            enabled=use_bf16):
            if rgb is None or cfg_scale == 1.0:
                eps = model(x, t, c=rgb, drop_mask=None)
            else:
                eps_cond = model(x, t, c=rgb, drop_mask=torch.zeros(x.shape[0], dtype=torch.bool, device=self.device))
                eps_uncond = model(x, t, c=rgb, drop_mask=torch.ones(x.shape[0], dtype=torch.bool, device=self.device))
        if rgb is None or cfg_scale == 1.0:
            return eps.float()
        eps_cond = eps_cond.float()
        eps_uncond = eps_uncond.float()
        return eps_uncond + cfg_scale * (eps_cond - eps_uncond)
