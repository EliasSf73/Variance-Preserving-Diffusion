#!/usr/bin/env python3
"""
Custom generative model for the Image Challenge.

We implement:
- A VP diffusion model with v-parameterization for training.
- A deterministic DDIM-style sampler in v-space, aimed at low NFE (1,2,4).

Additions:
- Training timestep sampling is slightly biased by truncating the top
  high-noise region (configurable via max_train_t_frac, default 0.9).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.base_model import BaseScheduler, BaseGenerativeModel
from src.network import UNet


# ======================================================================
# Scheduler: VP diffusion + v-parameterization + DDIM-style sampler
# ======================================================================


class CustomScheduler(BaseScheduler):
    """
    VP diffusion + v-parameterization.

    Timesteps: discrete indices t in {0, ..., num_train_timesteps-1}
    Forward:
      x_t = sqrt(alpha_cumprod[t]) * x0 + sqrt(1 - alpha_cumprod[t]) * eps
    Target:
      v   = sqrt(alpha_cumprod[t]) * eps - sqrt(1 - alpha_cumprod[t]) * x0

    For sampling, we use a deterministic DDIM-style update in v-space.
    """

    def _setup(
        self,
        beta_schedule: str = "cosine",
        beta_min: float = 1e-4,
        beta_max: float = 0.02,
        max_beta: float = 0.999,
        max_train_t_frac: float = 0.9,  # NEW: truncate highest-noise region in training
        **kwargs,
    ):
        T = self.num_train_timesteps
        self.beta_schedule = beta_schedule

        # store training timestep truncation fraction
        # (0 < max_train_t_frac <= 1.0)
        self.max_train_t_frac = max_train_t_frac

        if beta_schedule == "cosine":
            betas = self._betas_for_alpha_bar(T)
        elif beta_schedule == "linear":
            betas = torch.linspace(beta_min, beta_max, T)
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule}")

        betas = torch.clamp(betas, max=max_beta)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0]), alphas_cumprod[:-1]], dim=0
        )

        # register as buffers so .to(device) moves them
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

    def _betas_for_alpha_bar(self, T: int, max_beta: float = 0.999) -> torch.Tensor:
        """
        Cosine schedule from Nichol & Dhariwal ("Improved DDPM").

        alpha_bar(t) = cos^2( (t/steps + s)/(1+s) * pi/2 )
        """
        steps = T
        t = torch.linspace(0, steps, steps + 1)
        s = 0.008
        f = torch.cos((t / steps + s) / (1.0 + s) * torch.pi / 2) ** 2
        alpha_bar = f / f[0]
        betas = 1.0 - (alpha_bar[1:] / alpha_bar[:-1])
        return torch.clamp(betas, max=max_beta)

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
        """
        Extract coefficients at given timesteps t and reshape to [B,1,1,1].
        """
        # a: [T], t: [B]
        out = a.to(t.device)[t]  # [B]
        return out.view(-1, 1, 1, 1)

    # ------------ required API ------------

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Sample integer timesteps for training.

        CHANGE:
          Instead of uniform over {0, ..., T-1}, we truncate the top
          high-noise region by sampling from {0, ..., t_max-1}, where

            t_max = int(T * max_train_t_frac),   default max_train_t_frac=0.9

          This spends more training capacity on the timesteps actually
          used by our low-NFE samplers (especially NFE=1,2).
        """
        T = self.num_train_timesteps
        # high is exclusive in torch.randint, so we pick high=t_max
        t_max = int(T * self.max_train_t_frac)
        t_max = max(1, min(t_max, T))  # safety

        return torch.randint(
            low=0,
            high=t_max,
            size=(batch_size,),
            device=device,
            dtype=torch.long,
        )

    def forward_process(
        self, data: torch.Tensor, noise: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        q(x_t | x_0):
          x_t = sqrt(alpha_cumprod[t]) * x0 + sqrt(1 - alpha_cumprod[t]) * eps
        """
        assert data.shape == noise.shape
        sqrt_alpha_cumprod = self._extract(
            self.alphas_cumprod.sqrt(), t, data.shape
        )
        sqrt_one_minus_alpha_cumprod = self._extract(
            (1.0 - self.alphas_cumprod).sqrt(), t, data.shape
        )
        return sqrt_alpha_cumprod * data + sqrt_one_minus_alpha_cumprod * noise

    def get_target(
        self, data: torch.Tensor, noise: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        v-parameterization target:
          v = sqrt(alpha_cumprod[t]) * eps - sqrt(1 - alpha_cumprod[t]) * x0
        """
        sqrt_alpha_cumprod = self._extract(
            self.alphas_cumprod.sqrt(), t, data.shape
        )
        sqrt_one_minus_alpha_cumprod = self._extract(
            (1.0 - self.alphas_cumprod).sqrt(), t, data.shape
        )
        v = sqrt_alpha_cumprod * noise - sqrt_one_minus_alpha_cumprod * data
        return v

    def reverse_process_step(
        self,
        xt: torch.Tensor,
        pred_v: torch.Tensor,
        t: torch.Tensor,
        t_next: torch.Tensor,
    ) -> torch.Tensor:
        """
        Deterministic DDIM-style update using v-parameterization.

        Given x_t and v_theta(x_t, t), we recover:
          x0_hat  = a_t * x_t - b_t * v
          eps_hat = b_t * x_t + a_t * v

        Then for t_next:
          x_{t_next} = sqrt(alpha_cumprod[t_next]) * x0_hat
                     + sqrt(1 - alpha_cumprod[t_next]) * eps_hat

        This corresponds to DDIM with eta=0 in v-parameterization.
        """
        t = t.long()
        t_next = t_next.long()

        a_t = self._extract(self.alphas_cumprod.sqrt(), t, xt.shape)
        b_t = self._extract((1.0 - self.alphas_cumprod).sqrt(), t, xt.shape)

        # x0_hat and eps_hat from v and x_t
        x0_hat = a_t * xt - b_t * pred_v
        eps_hat = b_t * xt + a_t * pred_v

        a_next = self._extract(self.alphas_cumprod.sqrt(), t_next, xt.shape)
        b_next = self._extract((1.0 - self.alphas_cumprod).sqrt(), t_next, xt.shape)

        x_next = a_next * x0_hat + b_next * eps_hat
        return x_next


# ======================================================================
# Generative model wrapper
# ======================================================================


class CustomGenerativeModel(BaseGenerativeModel):
    """
    Generative model using CustomScheduler and the provided UNet.
    """

    def __init__(self, network: nn.Module, scheduler: BaseScheduler, **kwargs):
        super().__init__(network, scheduler, **kwargs)

    def compute_loss(
        self, data: torch.Tensor, noise: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """
        v-prediction diffusion loss:

          - sample t
          - sample eps ~ N(0, I)
          - x_t     = q(x_t | x0)
          - v_trg   = scheduler.get_target(x0, eps, t)
          - v_pred  = network(x_t, t)
          - loss    = MSE(v_pred, v_trg)
        """
        device = data.device
        B = data.size(0)

        # sample timesteps (now slightly biased via max_train_t_frac)
        t = self.scheduler.sample_timesteps(batch_size=B, device=device)

        # Gaussian noise
        eps = torch.randn_like(data)

        # forward process
        x_t = self.scheduler.forward_process(data, eps, t)

        # v target
        v_target = self.scheduler.get_target(data, eps, t)

        # network prediction
        v_pred = self.network(x_t, t)

        loss = F.mse_loss(v_pred, v_target)
        return loss

    def predict(self, xt: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Wrapper around the UNet. t is a [B] tensor of timesteps.
        """
        condition = kwargs.get("condition", None)
        return self.network(xt, t, condition=condition)

    @torch.no_grad()
    def sample(
        self,
        shape,
        num_inference_timesteps: int = 20,
        return_traj: bool = False,
        verbose: bool = False,
        **kwargs,
    ):
        """
        Deterministic DDIM-style sampler in v-parameterization.

        NFE-dependent timestep schedules:
          - K = 1 : shortened horizon (max_frac_1)
          - K = 2 : mildly shortened + pow(2) schedule (max_frac_2, rho=2)
          - K >= 4: full linear horizon (keeps strong NFE=4 performance)
        """
        device = self.device
        B, C, H, W = shape

        T = self.scheduler.num_train_timesteps
        K = num_inference_timesteps

        # hyperparams to tune
        max_frac_1 = 0.62   # for NFE = 1
        max_frac_2 = 0.90   # for NFE = 2
        rho_2      = 2.0    # exponent for the 2-step power schedule

        # ---- build timestep schedule t_seq of length K+1 ----
        if K == 1:
            # [t_start_1, 0]
            t_start_1 = int((T - 1) * max_frac_1)
            t_seq = torch.tensor([t_start_1, 0],
                                 device=device, dtype=torch.long)

        elif K == 2:
            # pow-2 schedule between t_start_2 and 0
            t_start_2 = (T - 1) * max_frac_2
            s = torch.linspace(0, 1, steps=K + 1, device=device)
            # t(s) goes from t_start_2 (s=0) to 0 (s=1)
            t_cont = t_start_2 * (1.0 - s**rho_2)
            t_seq = t_cont.round().long()

        else:
            # full linear horizon [T-1 -> 0] for K >= 4
            t_seq = torch.linspace(T - 1, 0, steps=K + 1,
                                   device=device).long()

        # ---- standard DDIM loop ----
        x = torch.randn(shape, device=device)
        traj = [x.clone()] if return_traj else None

        for i in range(K):
            t = t_seq[i]
            t_next = t_seq[i + 1]

            t_batch = t.expand(B)
            t_next_batch = t_next.expand(B)

            v_pred = self.predict(x, t_batch)
            x = self.scheduler.reverse_process_step(
                x, v_pred, t_batch, t_next_batch
            )

            if return_traj:
                traj.append(x.clone())

            if verbose and (i == 0 or i + 1 == K):
                print(f"[sample] step {i+1}/{K}: t={t.item()} -> {t_next.item()}")

        if return_traj:
            return x, traj
        return x


# ======================================================================
# Factory used by train.py / sampling.py
# ======================================================================


def create_custom_model(device: str = "cpu", **kwargs) -> nn.Module:
    """
    Factory function used by train.py and sampling.py.

    Known kwargs:
      - num_train_timesteps (int)
      - beta_schedule ("cosine" or "linear")
      - beta_min, beta_max
      - use_additional_condition (bool)
      - max_train_t_frac (float in (0,1], controls training timestep truncation)
    """
    use_additional_condition = kwargs.get("use_additional_condition", False)
    network = UNet(
        ch=128,
        ch_mult=[1, 2, 2, 2],
        attn=[1],
        num_res_blocks=4,
        dropout=0.1,
        use_additional_condition=use_additional_condition,
    )

    num_train_timesteps = kwargs.get("num_train_timesteps", 1000)
    beta_schedule = kwargs.get("beta_schedule", "cosine")
    beta_min = kwargs.get("beta_min", 1e-4)
    beta_max = kwargs.get("beta_max", 0.02)
    max_train_t_frac = kwargs.get("max_train_t_frac", 0.9)

    scheduler = CustomScheduler(
        num_train_timesteps=num_train_timesteps,
        beta_schedule=beta_schedule,
        beta_min=beta_min,
        beta_max=beta_max,
        max_train_t_frac=max_train_t_frac,
    )

    model = CustomGenerativeModel(network=network, scheduler=scheduler)
    model.to(device)
    return model


























# #!/usr/bin/env python3
# """
# Custom generative model for the Image Challenge.

# We implement:
# - A VP diffusion model with v-parameterization for training.
# - A deterministic DDIM-style sampler in v-space, aimed at low NFE (1,2,4).
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from src.base_model import BaseScheduler, BaseGenerativeModel
# from src.network import UNet


# # ======================================================================
# # Scheduler: VP diffusion + v-parameterization + DDIM-style sampler
# # ======================================================================


# class CustomScheduler(BaseScheduler):
#     """
#     VP diffusion + v-parameterization.

#     Timesteps: discrete indices t in {0, ..., num_train_timesteps-1}
#     Forward:
#       x_t = sqrt(alpha_cumprod[t]) * x0 + sqrt(1 - alpha_cumprod[t]) * eps
#     Target:
#       v   = sqrt(alpha_cumprod[t]) * eps - sqrt(1 - alpha_cumprod[t]) * x0

#     For sampling, we use a deterministic DDIM-style update in v-space.
#     """

#     def _setup(
#         self,
#         beta_schedule: str = "cosine",
#         beta_min: float = 1e-4,
#         beta_max: float = 0.02,
#         max_beta: float = 0.999,
#         **kwargs,
#     ):
#         T = self.num_train_timesteps
#         self.beta_schedule = beta_schedule

#         if beta_schedule == "cosine":
#             betas = self._betas_for_alpha_bar(T)
#         elif beta_schedule == "linear":
#             betas = torch.linspace(beta_min, beta_max, T)
#         else:
#             raise ValueError(f"Unknown beta_schedule: {beta_schedule}")

#         betas = torch.clamp(betas, max=max_beta)

#         alphas = 1.0 - betas
#         alphas_cumprod = torch.cumprod(alphas, dim=0)
#         alphas_cumprod_prev = torch.cat(
#             [torch.tensor([1.0]), alphas_cumprod[:-1]], dim=0
#         )

#         # register as buffers so .to(device) moves them
#         self.register_buffer("betas", betas)
#         self.register_buffer("alphas", alphas)
#         self.register_buffer("alphas_cumprod", alphas_cumprod)
#         self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

#     def _betas_for_alpha_bar(self, T: int, max_beta: float = 0.999) -> torch.Tensor:
#         """
#         Cosine schedule from Nichol & Dhariwal ("Improved DDPM").

#         alpha_bar(t) = cos^2( (t/steps + s)/(1+s) * pi/2 )
#         """
#         steps = T
#         t = torch.linspace(0, steps, steps + 1)
#         s = 0.008
#         f = torch.cos((t / steps + s) / (1.0 + s) * torch.pi / 2) ** 2
#         alpha_bar = f / f[0]
#         betas = 1.0 - (alpha_bar[1:] / alpha_bar[:-1])
#         return torch.clamp(betas, max=max_beta)

#     def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
#         """
#         Extract coefficients at given timesteps t and reshape to [B,1,1,1].
#         """
#         # a: [T], t: [B]
#         out = a.to(t.device)[t]  # [B]
#         return out.view(-1, 1, 1, 1)

#     # ------------ required API ------------

#     def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
#         """
#         Sample integer timesteps uniformly from {0, ..., T-1}.
#         """
#         return torch.randint(
#             low=0,
#             high=self.num_train_timesteps,
#             size=(batch_size,),
#             device=device,
#             dtype=torch.long,
#         )

#     def forward_process(
#         self, data: torch.Tensor, noise: torch.Tensor, t: torch.Tensor
#     ) -> torch.Tensor:
#         """
#         q(x_t | x_0):
#           x_t = sqrt(alpha_cumprod[t]) * x0 + sqrt(1 - alpha_cumprod[t]) * eps
#         """
#         assert data.shape == noise.shape
#         sqrt_alpha_cumprod = self._extract(
#             self.alphas_cumprod.sqrt(), t, data.shape
#         )
#         sqrt_one_minus_alpha_cumprod = self._extract(
#             (1.0 - self.alphas_cumprod).sqrt(), t, data.shape
#         )
#         return sqrt_alpha_cumprod * data + sqrt_one_minus_alpha_cumprod * noise

#     def get_target(
#         self, data: torch.Tensor, noise: torch.Tensor, t: torch.Tensor
#     ) -> torch.Tensor:
#         """
#         v-parameterization target:
#           v = sqrt(alpha_cumprod[t]) * eps - sqrt(1 - alpha_cumprod[t]) * x0
#         """
#         sqrt_alpha_cumprod = self._extract(
#             self.alphas_cumprod.sqrt(), t, data.shape
#         )
#         sqrt_one_minus_alpha_cumprod = self._extract(
#             (1.0 - self.alphas_cumprod).sqrt(), t, data.shape
#         )
#         v = sqrt_alpha_cumprod * noise - sqrt_one_minus_alpha_cumprod * data
#         return v

#     def reverse_process_step(
#         self,
#         xt: torch.Tensor,
#         pred_v: torch.Tensor,
#         t: torch.Tensor,
#         t_next: torch.Tensor,
#     ) -> torch.Tensor:
#         """
#         Deterministic DDIM-style update using v-parameterization.

#         Given x_t and v_theta(x_t, t), we recover:
#           x0_hat  = a_t * x_t - b_t * v
#           eps_hat = b_t * x_t + a_t * v

#         Then for t_next:
#           x_{t_next} = sqrt(alpha_cumprod[t_next]) * x0_hat
#                      + sqrt(1 - alpha_cumprod[t_next]) * eps_hat

#         This corresponds to DDIM with eta=0 in v-parameterization.
#         """
#         t = t.long()
#         t_next = t_next.long()

#         a_t = self._extract(self.alphas_cumprod.sqrt(), t, xt.shape)
#         b_t = self._extract((1.0 - self.alphas_cumprod).sqrt(), t, xt.shape)

#         # x0_hat and eps_hat from v and x_t
#         x0_hat = a_t * xt - b_t * pred_v
#         eps_hat = b_t * xt + a_t * pred_v

#         a_next = self._extract(self.alphas_cumprod.sqrt(), t_next, xt.shape)
#         b_next = self._extract((1.0 - self.alphas_cumprod).sqrt(), t_next, xt.shape)

#         x_next = a_next * x0_hat + b_next * eps_hat
#         return x_next


# # ======================================================================
# # Generative model wrapper
# # ======================================================================


# class CustomGenerativeModel(BaseGenerativeModel):
#     """
#     Generative model using CustomScheduler and the provided UNet.
#     """

#     def __init__(self, network: nn.Module, scheduler: BaseScheduler, **kwargs):
#         super().__init__(network, scheduler, **kwargs)

#     def compute_loss(
#         self, data: torch.Tensor, noise: torch.Tensor, **kwargs
#     ) -> torch.Tensor:
#         """
#         v-prediction diffusion loss:

#           - sample t
#           - sample eps ~ N(0, I)
#           - x_t     = q(x_t | x0)
#           - v_trg   = scheduler.get_target(x0, eps, t)
#           - v_pred  = network(x_t, t)
#           - loss    = MSE(v_pred, v_trg)
#         """
#         device = data.device
#         B = data.size(0)

#         # sample timesteps
#         t = self.scheduler.sample_timesteps(batch_size=B, device=device)

#         # Gaussian noise
#         eps = torch.randn_like(data)

#         # forward process
#         x_t = self.scheduler.forward_process(data, eps, t)

#         # v target
#         v_target = self.scheduler.get_target(data, eps, t)

#         # network prediction
#         v_pred = self.network(x_t, t)

#         loss = F.mse_loss(v_pred, v_target)
#         return loss

#     def predict(self, xt: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
#         """
#         Wrapper around the UNet. t is a [B] tensor of timesteps.
#         """
#         condition = kwargs.get("condition", None)
#         return self.network(xt, t, condition=condition)
#     @torch.no_grad()
    
#     def sample(
#         self,
#         shape,
#         num_inference_timesteps: int = 20,
#         return_traj: bool = False,
#         verbose: bool = False,
#         **kwargs,
#     ):
#         """
#         Deterministic DDIM-style sampler in v-parameterization.

#         NFE-dependent timestep schedules:
#           - K = 1 : shortened horizon (max_frac_1)
#           - K = 2 : mildly shortened + pow(2) schedule (max_frac_2, rho=2)
#           - K >= 4: full linear horizon (keeps strong NFE=4 performance)
#         """
#         device = self.device
#         B, C, H, W = shape

#         T = self.scheduler.num_train_timesteps
#         K = num_inference_timesteps

#         # hyperparams to tune
#         max_frac_1 = 0.62   # for NFE = 1  (you already explored around here)
#         max_frac_2 = 0.90   # for NFE = 2  (NEW: start a bit below T-1)
#         rho_2      = 2.0    # exponent for the 2-step power schedule

#         # ---- build timestep schedule t_seq of length K+1 ----
#         if K == 1:
#             # [t_start_1, 0]
#             t_start_1 = int((T - 1) * max_frac_1)
#             t_seq = torch.tensor([t_start_1, 0],
#                                  device=device, dtype=torch.long)

#         elif K == 2:
#             # pow-2 schedule between t_start_2 and 0
#             t_start_2 = (T - 1) * max_frac_2
#             s = torch.linspace(0, 1, steps=K + 1, device=device)
#             # t(s) goes from t_start_2 (s=0) to 0 (s=1)
#             t_cont = t_start_2 * (1.0 - s**rho_2)
#             t_seq = t_cont.round().long()

#         else:
#             # full linear horizon [T-1 -> 0] for K >= 4
#             t_seq = torch.linspace(T - 1, 0, steps=K + 1,
#                                    device=device).long()

#         # ---- standard DDIM loop ----
#         x = torch.randn(shape, device=device)
#         traj = [x.clone()] if return_traj else None

#         for i in range(K):
#             t = t_seq[i]
#             t_next = t_seq[i + 1]

#             t_batch = t.expand(B)
#             t_next_batch = t_next.expand(B)

#             v_pred = self.predict(x, t_batch)
#             x = self.scheduler.reverse_process_step(x, v_pred,
#                                                     t_batch, t_next_batch)

#             if return_traj:
#                 traj.append(x.clone())

#             if verbose and (i == 0 or i + 1 == K):
#                 print(f"[sample] step {i+1}/{K}: t={t.item()} -> {t_next.item()}")

#         if return_traj:
#             return x, traj
#         return x

#     # def sample(
#     #     self,
#     #     shape,
#     #     num_inference_timesteps: int = 20,
#     #     return_traj: bool = False,
#     #     verbose: bool = False,
#     #     **kwargs,
#     # ):
#     #     device = self.device
#     #     B, C, H, W = shape

#     #     T = self.scheduler.num_train_timesteps
#     #     K = num_inference_timesteps

#     #     # --- timestep schedule depending on K ---
#     #     if K == 1:
#     #         # shorter horizon for 1-step
#     #         max_frac = 0.62  # try 0.5, 0.7, 0.8 later
#     #         t_start = int((T - 1) * max_frac)
#     #         t_seq = torch.tensor([t_start, 0], device=device, dtype=torch.long)

#     #     elif K == 2:
#     #         # pow-2 schedule over full horizon (this gave good FID for NFE=2)
#     #         s = torch.linspace(0, 1, steps=K + 1, device=device)
#     #         rho = 2.0
#     #         t_cont = (1.0 - s**rho) * (T - 1)
#     #         t_seq = t_cont.round().long()

#     #     else:
#     #         # linear schedule over full horizon (keeps strong NFE=4 result)
#     #         t_seq = torch.linspace(T - 1, 0, steps=K + 1, device=device).long()

#     #     # --- standard DDIM loop (unchanged) ---
#     #     x = torch.randn(shape, device=device)
#     #     traj = [x.clone()] if return_traj else None

#     #     for i in range(K):
#     #         t = t_seq[i]
#     #         t_next = t_seq[i + 1]

#     #         t_batch = t.expand(B)
#     #         t_next_batch = t_next.expand(B)

#     #         v_pred = self.predict(x, t_batch)
#     #         x = self.scheduler.reverse_process_step(x, v_pred, t_batch, t_next_batch)

#     #         if return_traj:
#     #             traj.append(x.clone())

#     #         if verbose and (i == 0 or i + 1 == K):
#     #             print(f"[sample] step {i+1}/{K}: t={t.item()} -> {t_next.item()}")

#     #     if return_traj:
#     #         return x, traj
#     #     return x

#     # @torch.no_grad()
#     # def sample(
#     #     self,
#     #     shape,
#     #     num_inference_timesteps: int = 20,
#     #     return_traj: bool = False,
#     #     verbose: bool = False,
#     #     **kwargs,
#     # ):
#     #     """
#     #     Deterministic DDIM-style sampler in v-parameterization.

#     #     We use:
#     #       - linear time grid for K >= 4 (e.g., NFE=4)
#     #       - power-shaped grid for K == 2
#     #       - trivial [T-1, 0] for K == 1
#     #     """
#     #     device = self.device
#     #     B, C, H, W = shape

#     #     T = self.scheduler.num_train_timesteps
#     #     K = num_inference_timesteps

#     #     if K == 1:
#     #         max_frac = 0.7   # try 0.5, 0.7, 0.8 later
#     #     elif K == 2:
#     #         max_frac = 0.85  # milder for 2 steps
#     #     else:
#     #         max_frac = 1.0   # full horizon for K>=4 (keep your good NFE=4)

#     #     t_start = int((T - 1) * max_frac)

#     #     # build schedule from t_start down to 0
#     #     if K == 1:
#     #         # just [t_start, 0]
#     #         t_seq = torch.tensor([t_start, 0], device=device, dtype=torch.long)
#     #     elif K == 2:
#     #         # still use a slightly power-shaped grid but between t_start and 0
#     #         s = torch.linspace(0, 1, steps=K + 1, device=device)
#     #         rho = 2.0
#     #         t_cont = t_start * (1.0 - s**rho)
#     #         t_seq = t_cont.round().long()
#     #     else:
#     #         # linear between t_start and 0
#     #         t_seq = torch.linspace(t_start, 0, steps=K + 1, device=device).long()


#     #     # --- standard DDIM loop ---
#     #     x = torch.randn(shape, device=device)
#     #     traj = [x.clone()] if return_traj else None

#     #     for i in range(K):
#     #         t = t_seq[i]
#     #         t_next = t_seq[i + 1]

#     #         t_batch = t.expand(B)
#     #         t_next_batch = t_next.expand(B)

#     #         v_pred = self.predict(x, t_batch)
#     #         x = self.scheduler.reverse_process_step(x, v_pred, t_batch, t_next_batch)

#     #         if return_traj:
#     #             traj.append(x.clone())

#     #         if verbose and (i == 0 or i + 1 == K):
#     #             print(
#     #                 f"[sample] step {i+1}/{K}: "
#     #                 f"t={t.item()} -> {t_next.item()}"
#     #             )

#     #     if return_traj:
#     #         return x, traj
#     #     return x

#     # @torch.no_grad()
#     # def sample(
#     #     self,
#     #     shape,
#     #     num_inference_timesteps: int = 20,
#     #     return_traj: bool = False,
#     #     verbose: bool = False,
#     #     **kwargs,
#     # ):
#     #     """
#     #     Deterministic DDIM-style sampler in v-parameterization.

#     #     - Build a decreasing timestep schedule from T-1 down to 0 with
#     #       length = num_inference_timesteps + 1.
#     #     - Start from x_{t_max} ~ N(0, I)
#     #     - For each pair (t_i, t_{i+1}), do one DDIM step.
#     #     """
#     #     device = self.device
#     #     B, C, H, W = shape

#     #     T = self.scheduler.num_train_timesteps
#     #     # e.g. K=4 -> [T-1, ..., 0] with 5 points
#     #     # T = self.scheduler.num_train_timesteps
#     #     K = num_inference_timesteps

#     #     s = torch.linspace(0, 1, steps=K + 1, device=device)
#     #     rho = 2.0  # you can experiment with 1.5, 2.0, 3.0 later
#     #     t_cont = (1.0 - s**rho) * (T - 1)
#     #     t_seq = t_cont.round().long()

#     #     x = torch.randn(shape, device=device)
#     #     traj = [x.clone()] if return_traj else None

#     #     for i in range(num_inference_timesteps):
#     #         t = t_seq[i]
#     #         t_next = t_seq[i + 1]

#     #         t_batch = t.expand(B)
#     #         t_next_batch = t_next.expand(B)

#     #         v_pred = self.predict(x, t_batch)
#     #         x = self.scheduler.reverse_process_step(x, v_pred, t_batch, t_next_batch)

#     #         if return_traj:
#     #             traj.append(x.clone())

#     #         if verbose and (i == 0 or i + 1 == num_inference_timesteps):
#     #             print(f"[sample] step {i+1}/{num_inference_timesteps}: "
#     #                   f"t={t.item()} -> {t_next.item()}")

#     #     if return_traj:
#     #         return x, traj
#     #     return x
#     # @torch.no_grad()
#     # def sample(
#     #     self,
#     #     shape,
#     #     num_inference_timesteps: int = 20,
#     #     return_traj: bool = False,
#     #     verbose: bool = False,
#     #     **kwargs,
#     # ):
#     #     """
#     #     2nd-order deterministic sampler (Heun / predictor-corrector) in v-parameterization.

#     #     - Build a decreasing timestep schedule from T-1 down to 0 with
#     #       length = num_inference_timesteps + 1.
#     #     - Start from x_{t_max} ~ N(0, I)
#     #     - For each pair (t_i, t_{i+1}), do:
#     #         1) v_t       = v_theta(x_t, t)
#     #         2) x_pred    = reverse_step(x_t, v_t, t, t_next)
#     #         3) v_t_next  = v_theta(x_pred, t_next)
#     #         4) v_avg     = 0.5 * (v_t + v_t_next)
#     #         5) x_next    = reverse_step(x_t, v_avg, t, t_next)
#     #     """
#     #     device = self.device
#     #     B, C, H, W = shape

#     #     T = self.scheduler.num_train_timesteps
#     #     # simple linear schedule in index space: [T-1, ..., 0]
#     #     t_seq = torch.linspace(
#     #         T - 1, 0, steps=num_inference_timesteps + 1, device=device
#     #     ).long()

#     #     # initial noise
#     #     x = torch.randn(shape, device=device)
#     #     traj = [x.clone()] if return_traj else None

#     #     for i in range(num_inference_timesteps):
#     #         t = t_seq[i]
#     #         t_next = t_seq[i + 1]

#     #         t_batch = t.expand(B)
#     #         t_next_batch = t_next.expand(B)

#     #         # 1) slope at start
#     #         v_t = self.predict(x, t_batch)

#     #         # 2) predictor step
#     #         x_pred = self.scheduler.reverse_process_step(
#     #             x, v_t, t_batch, t_next_batch
#     #         )

#     #         # 3) slope at predicted end
#     #         v_t_next = self.predict(x_pred, t_next_batch)

#     #         # 4) average slope
#     #         v_avg = 0.5 * (v_t + v_t_next)

#     #         # 5) corrector step from original x_t using v_avg
#     #         x = self.scheduler.reverse_process_step(
#     #             x, v_avg, t_batch, t_next_batch
#     #         )

#     #         if return_traj:
#     #             traj.append(x.clone())

#     #         if verbose and (i == 0 or i + 1 == num_inference_timesteps):
#     #             print(
#     #                 f"[sample-2nd] step {i+1}/{num_inference_timesteps}: "
#     #                 f"t={t.item()} -> {t_next.item()}"
#     #             )

#     #     if return_traj:
#     #         return x, traj
#     #     return x

# # ======================================================================
# # Factory used by train.py / sampling.py
# # ======================================================================


# def create_custom_model(device: str = "cpu", **kwargs) -> nn.Module:
#     """
#     Factory function used by train.py and sampling.py.

#     Known kwargs:
#       - num_train_timesteps (int)
#       - beta_schedule ("cosine" or "linear")
#       - beta_min, beta_max
#       - use_additional_condition (bool)
#     """
#     use_additional_condition = kwargs.get("use_additional_condition", False)
#     network = UNet(
#         ch=128,
#         ch_mult=[1, 2, 2, 2],
#         attn=[1],
#         num_res_blocks=4,
#         dropout=0.1,
#         use_additional_condition=use_additional_condition,
#     )

#     num_train_timesteps = kwargs.get("num_train_timesteps", 1000)
#     beta_schedule = kwargs.get("beta_schedule", "cosine")
#     beta_min = kwargs.get("beta_min", 1e-4)
#     beta_max = kwargs.get("beta_max", 0.02)

#     scheduler = CustomScheduler(
#         num_train_timesteps=num_train_timesteps,
#         beta_schedule=beta_schedule,
#         beta_min=beta_min,
#         beta_max=beta_max,
#     )

#     model = CustomGenerativeModel(network=network, scheduler=scheduler)
#     model.to(device)
#     return model
















# # """
# # Template for implementing custom generative models
# # Students should create their own implementation by inheriting from the base classes.

# # This file provides skeleton code for implementing generative models.
# # Students need to implement the TODO sections in their own files.
# # """

# # import torch
# # from src.base_model import BaseScheduler, BaseGenerativeModel
# # from src.network import UNet


# # # ============================================================================
# # # GENERATIVE MODEL SKELETON
# # # ============================================================================

# # class CustomScheduler(BaseScheduler):
# #     """
# #     Custom Scheduler Skeleton
    
# #     TODO: Students need to implement this class in their own file.
# #     Required methods:
# #     1. sample_timesteps: Sample random timesteps for training
# #     2. forward_process: Apply forward process to transform data
# #     3. reverse_process_step: Perform one step of the reverse process
# #     4. get_target: Get target for model prediction
# #     """
    
# #     def __init__(self, num_train_timesteps: int = 1000, **kwargs):
# #         super().__init__(num_train_timesteps, **kwargs)
# #         # TODO: Initialize your scheduler-specific parameters (e.g., betas, alphas, sigma_min
    
# #     def sample_timesteps(self, batch_size: int, device: torch.device):
# #         """
# #         Sample random timesteps for training.
        
# #         Returns:
# #             Tensor of shape (batch_size,) with timestep values
# #         """
# #         raise NotImplementedError("Students need to implement this method")
    
# #     def forward_process(self, data, noise, t):
# #         """
# #         Apply forward process to add noise to clean data.
        
# #         Args:
# #             data: Clean data tensor
# #             noise: Noise tensor
# #             t: Timestep tensor
            
# #         Returns:
# #             Noisy data at timestep t
# #         """
# #         raise NotImplementedError("Students need to implement this method")
    
# #     def reverse_process_step(self, xt, pred, t, t_next):
# #         """
# #         Perform one step of the reverse (denoising) process.
        
# #         Args:
# #             xt: Current noisy data
# #             pred: Model prediction (e.g., predicted noise, velocity, or x0)
# #             t: Current timestep
# #             t_next: Next timestep
            
# #         Returns:
# #             Updated data at timestep t_next
# #         """
# #         raise NotImplementedError("Students need to implement this method")
    
# #     def get_target(self, data, noise, t):
# #         """
# #         Get the target for model prediction (what the network should learn to predict).
        
# #         Args:
# #             data: Clean data
# #             noise: Noise
# #             t: Timestep
            
# #         Returns:
# #             Target tensor (e.g., noise for DDPM, velocity for Flow Matching)
# #         """
# #         raise NotImplementedError("Students need to implement this method")


# # class CustomGenerativeModel(BaseGenerativeModel):
# #     """
# #     Custom Generative Model Skeleton
    
# #     Students need to implement this class by inheriting from BaseGenerativeModel.
# #     This class wraps the network and scheduler to provide training and sampling interfaces.
# #     """
    
# #     def __init__(self, network, scheduler, **kwargs):
# #         super().__init__(network, scheduler, **kwargs)
# #         # TODO: Initialize your model-specific parameters (e.g., EMA, loss weights)
    
# #     def compute_loss(self, data, noise, **kwargs):
# #         """
# #         Compute the training loss.
        
# #         Args:
# #             data: Clean data batch
# #             noise: Noise batch (or x0 for flow models)
# #             **kwargs: Additional arguments
            
# #         Returns:
# #             Loss tensor
# #         """
# #         raise NotImplementedError("Students need to implement this method")
    
# #     def predict(self, xt, t, **kwargs):
# #         """
# #         Make prediction given noisy data and timestep.
        
# #         Args:
# #             xt: Noisy data
# #             t: Timestep
# #             **kwargs: Additional arguments (e.g., condition for additional timestep)
            
# #         Returns:
# #             Model prediction
# #         """
# #         raise NotImplementedError("Students need to implement this method")
    
# #     def sample(self, shape, num_inference_timesteps=20, return_traj=False, verbose=False, **kwargs):
# #         """
# #         Generate samples from noise using the reverse process.
        
# #         Args:
# #             shape: Shape of samples to generate (batch_size, channels, height, width)
# #             num_inference_timesteps: Number of denoising steps (NFE)
# #             return_traj: Whether to return the full trajectory
# #             verbose: Whether to show progress
# #             **kwargs: Additional arguments
            
# #         Returns:
# #             Generated samples (or trajectory if return_traj=True)
# #         """
# #         raise NotImplementedError("Students need to implement this method")


# # # ============================================================================
# # # EXAMPLE USAGE
# # # ============================================================================

# # def create_custom_model(device="cpu", **kwargs):
# #     """
# #     Example function to create a custom generative model.
    
# #     Students should modify this function to create their specific model.
    
# #     Args:
# #         device: Device to place model on
# #         **kwargs: Additional arguments that can be passed to network or scheduler
# #                   (e.g., num_train_timesteps, use_additional_condition for scalar conditions
# #                    like step size in Shortcut Models or end timestep in Consistency Trajectory Models, etc.)
# #     """
    
# #     # Create U-Net backbone with FIXED hyperparameters
# #     # DO NOT MODIFY THESE HYPERPARAMETERS
# #     network = UNet(
# #         ch=128,
# #         ch_mult=[1, 2, 2, 2],
# #         attn=[1],
# #         num_res_blocks=4,
# #         dropout=0.1,
# #         use_additional_condition=kwargs.get('use_additional_condition', False)
# #     )
    
# #     # Extract scheduler parameters with defaults
# #     num_train_timesteps = kwargs.get('num_train_timesteps', 1000)
    
# #     # Create your scheduler
# #     scheduler = CustomScheduler(num_train_timesteps=num_train_timesteps, **kwargs)
    
# #     # Create your model
# #     model = CustomGenerativeModel(network, scheduler, **kwargs)
    
# #     return model.to(device)