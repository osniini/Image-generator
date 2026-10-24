import torch
import torch.nn.functional as F


class Diffusion:
    def __init__(self, timesteps=1000, device="cuda"):
        self.T = timesteps
        self.device = device
        
        # Noise schedule: how much noise to add at step t
        self.betas = torch.linspace(1e-4, 0.02, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0) # How many % of the original picture is left

    # Training uses Denoising Diffusion Probabilistic Models (DDPM) always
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
    def sample(self, model, n_samples, rgb=None, method="ddim", steps=50, cfg_scale=2.5,
               initial_noise=None):
        """Generation: 'ddpm' (all steps) or 'ddim' (n steps)."""
        if initial_noise is None:
            x = torch.randn(n_samples, 3, 128, 128, device=self.device)
        else:
            if initial_noise.shape != (n_samples, 3, 128, 128):
                raise ValueError("initial_noise must have shape [n_samples, 3, 128, 128]")
            x = initial_noise.to(self.device).clone()

        # Generation using DDPM: Denoise through all timesteps from T-1 to 0
        if method == "ddpm":
            for t_idx in reversed(range(self.T)):
                t = torch.full((n_samples,), t_idx, device=self.device, dtype=torch.long) # t vector for each sample
                eps = self._predict_eps_cfg(model, x, t, rgb, cfg_scale)

                alpha = self.alphas[t_idx]
                alpha_bar = self.alphas_cumprod[t_idx]
                beta = self.betas[t_idx]

                # Add noise to prevent an "average image"
                noise = torch.randn_like(x) if t_idx > 0 else 0.0
                x = (1 / torch.sqrt(alpha)) * (x - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * eps) + torch.sqrt(beta) * noise
            return x

        # Generation using Denoising Diffusion Implicit Models (DDIM): Estimate the final image through n timesteps
        elif method == "ddim":
            times = torch.linspace(0, self.T - 1, steps, dtype=torch.long, device=self.device)
            time_pairs = list(zip(times[:-1], times[1:]))

            for t_prev, t_curr in reversed(time_pairs):
                t = torch.full((n_samples,), t_curr, device=self.device, dtype=torch.long)
                eps = self._predict_eps_cfg(model, x, t, rgb, cfg_scale)

                alpha_curr = self.alphas_cumprod[t_curr]
                alpha_prev = self.alphas_cumprod[t_prev]

                pred_x0 = (x - torch.sqrt(1.0 - alpha_curr) * eps) / torch.sqrt(alpha_curr)
                pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

                x = torch.sqrt(alpha_prev) * pred_x0 + torch.sqrt(1.0 - alpha_prev) * eps
            return x

    # Classifier-Free Guidance for rgb color adjustment
    def _predict_eps_cfg(self, model, x, t, rgb, cfg_scale):
        if rgb is None or cfg_scale == 1.0:
            return model(x, t, c=rgb, drop_mask=None)
        eps_cond = model(x, t, c=rgb, drop_mask=torch.zeros(x.shape[0], dtype=torch.bool, device=self.device))
        eps_uncond = model(x, t, c=rgb, drop_mask=torch.ones(x.shape[0], dtype=torch.bool, device=self.device))
        return eps_uncond + cfg_scale * (eps_cond - eps_uncond)
