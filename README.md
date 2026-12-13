# Diffusion Image Generator

A color-conditioned *pixel-space* diffusion model built from scratch in PyTorch. It uses the same core diffusion mechanics behind Stable Diffusion (DDPM noise-prediction training, a U-Net backbone with self-attention, DDIM sampling, and Classifier-Free Guidance), operating directly on 128×128 RGB images conditioned on a target color.

[Jump to Outputs →](#outputs)

## Math

### Noise Schedule

Diffusion gradually destroys an image over $T = 1000$ discrete timesteps using a linear variance schedule $\beta_1, \dots, \beta_T$ from $0.0001$ to $0.02$:

$$\alpha_t = 1 - \beta_t, \qquad \bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$$

Here $\bar{\alpha}_t$ represents how much of the original signal remains at step $t$. Near $t = 0$, $\bar{\alpha}_t \approx 1$ (almost clean), near $t = T - 1$, $\bar{\alpha}_t \approx 0$ (almost pure Gaussian noise).

### Training (Forward Process + Noise Prediction)

Rather than adding noise step by step, the forward process jumps straight to any timestep $t$ in closed form:

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \qquad \epsilon \sim N(0, I)$$

For each training batch:
1. Sample a random timestep $t \sim \text{Uniform}\{0, \dots, T-1\}$ and Gaussian noise $\epsilon \sim N(0, I)$.
2. Corrupt the clean image $x_0$ into $x_t$ using the formula above.
3. Feed $(x_t, t, c)$ into the **U-Net** $\epsilon_\theta(x_t, t, c)$, where $c \in [0, 1]^3$ is the target RGB color.
   - **Condition dropout (15%):** With probability $0.15$, $c$ is replaced by a learned null embedding (denoted $\varnothing$) so the same network learns both conditional and unconditional generation (required for Classifier-Free Guidance).
   - Inside the U-Net (`src/unet.py`), $t$ (sinusoidal + MLP) and $c$ (MLP) are summed into a 256-dim embedding injected into every ResNet block, with 2D self-attention at the lowest resolutions (16×16 and 8×8).
4. Minimize the Mean Squared Error between the true noise and the predicted noise:

$$\mathcal{L}(\theta) = \mathbb{E}_{x_0, t, \epsilon}\left[\,\|\epsilon - \epsilon_\theta(x_t, t, c)\|_2^2\,\right]$$

5. Maintain an **Exponential Moving Average (EMA)** copy of the weights ($\beta_{\text{EMA}} = 0.995$), which produces cleaner samples than the raw training weights.

### Generation (Reverse Process with DDIM + CFG)

Generation starts from pure Gaussian noise $x_T \sim N(0, I)$ and iteratively denoises it over a sub-sequence of `steps` timesteps (default `50`) from $T-1$ down to $0$.

1. **Classifier-Free Guidance (CFG):** At each step, when color conditioning is enabled and `cfg_scale != 1.0`, the model predicts noise twice—once with the target color $c$ and once with the null embedding $\varnothing$—and extrapolates toward the conditioned prediction:

$$\tilde{\epsilon}_\theta(x_t, t, c) = \epsilon_\theta(x_t, t, \varnothing) + s \cdot \bigl(\epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \varnothing)\bigr)$$

   Higher guidance scale $s$ pushes outputs closer to the requested color at the cost of diversity.

2. **DDIM Update:** Rearranging the forward equation gives the model's current estimate of the clean image $\hat{x}_0$, clamped to $[-1, 1]$:

$$\hat{x}_0 = \text{clamp}\!\left(\frac{x_t - \sqrt{1 - \bar{\alpha}_t}\,\tilde{\epsilon}}{\sqrt{\bar{\alpha}_t}},\; -1,\; 1\right)$$

   Then DDIM deterministically steps to the previous (less noisy) timestep $t_{\text{prev}}$:

$$x_{t_{\text{prev}}} = \sqrt{\bar{\alpha}_{t_{\text{prev}}}}\,\hat{x}_0 + \sqrt{1 - \bar{\alpha}_{t_{\text{prev}}}}\,\tilde{\epsilon}$$

3. After the final step at $t = 0$, the clamped $\hat{x}_0$ is mapped from $[-1, 1]$ back to 8-bit RGB `[0, 255]`.

---

## 2. How to Use This Repo

### Setup

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

### 1. Preprocess a Dataset

Download any of the datasets below, place the raw files under `data/raw/`, and run the matching preprocessing script. Each script crops/resizes images and writes `images/`, `images.txt`, and `colors.pt` into `data/processed_<name>_128/`:

| Dataset | Raw Path | Output |
| :--- | :--- | :--- |
| [CUB-200-2011 (Birds)](https://www.kaggle.com/datasets/wenewone/cub2002011) | `data/raw/CUB_200_2011` | `data/processed_birds_128` |
| [Butterfly Image Classification](https://www.kaggle.com/datasets/phucthaiv02/butterfly-image-classification) | `data/raw/butterflies` | `data/processed_butterflies_128` |
| [Human Faces](https://www.kaggle.com/datasets/ashwingupta3012/human-faces) | `data/raw/faces` | `data/processed_faces_128` |
| [Oxford 17 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/17/index.html) | `data/raw/flowers17/jpg` | `data/processed_flowers_128` |

```bash
uv run python src/preprocess/birds.py
uv run python src/preprocess/butterflies.py
uv run python src/preprocess/faces.py
uv run python src/preprocess/flowers.py
```

> These datasets were originally curated for image classification, so they contain many varied and challenging compositions—making generation harder with limited compute (RTX 3080). **Butterflies** and **flowers** produced the cleanest results, especially with CFG, while **faces** and **birds** captured recognizable features but remained noticeably rougher. Training on a smaller subset of a dataset yields sharper outputs, though at the cost of stronger overfitting.

### 2. Train a Model

```bash
uv run python src/train.py --data-dir data/processed_birds_128 --output-dir birds
```

- `--output-dir` is required; relative names (like `birds`) are placed under `runs/` (i.e., `runs/birds/`).
- Periodic checkpoints (`model.pt`, `model_ema.pt`), sample grids (`samples/`), and TensorBoard logs (`tensorboard/`) are written to `runs/<name>/`.
- When training finishes, the final EMA weights are also exported to `models/<name>.pt` for easy use in the GUI and CLI.
- Useful flags: `--epochs`, `--lr`, `--sample-every`, `--val-fraction`, `--max-images`, `--init-checkpoint`.

Monitor training curves and sample grids with TensorBoard:

```bash
uv run tensorboard --logdir runs
```

### 3. Generate Images

**Desktop GUI:**

```bash
uv run python src/gui.py
```

The GUI lists all `.pt` checkpoints in `models/`, lets you pick a conditioning color (or disable color conditioning), adjust image count, DDIM steps, CFG scale, and seed, preview both final images and denoising evolution, and saves results under `outputs/<timestamp>/`.

**CLI:**

```bash
uv run python src/generate.py --checkpoint models/birds.pt --color '#665c4d' --count 4 --output outputs/birds.png
```

Optional flags:
- Omit `--color` for unconditional generation.
- `--steps 50` — number of DDIM sampling steps (2–1000).
- `--cfg-scale 1.0` — color guidance strength.
- `--seed 42` — random seed for reproducible outputs.
- `--save-evolution` — saves a strip showing every DDIM step and its clean-image prediction $\hat{x}_0$.
- `--data-dir data/processed_birds_128` — optional diagnostic that saves a `*_similarity.png` side-by-side comparison with the closest training image by pixel RGB similarity.

### Project Layout

```text
src/
├── diffusion.py    # Noise schedule, forward process, DDPM loss, DDIM + CFG sampling
├── unet.py         # Color- and time-conditioned U-Net
├── modules.py      # Sinusoidal embeddings, ResNet blocks, 2D self-attention
├── dataset.py      # Dataset loader for processed images + colors.pt
├── train.py        # Training loop, EMA, validation, TensorBoard logging
├── generate.py     # CLI image generator + DDIM evolution preview
├── gui.py          # Tkinter desktop GUI ("Image studio")
├── similarity.py   # Optional nearest-training-image RGB similarity check
└── preprocess/     # Dataset preparation scripts (birds, butterflies, faces, flowers)
```

## Outputs

### Generated Samples

![Generated butterfly](readme_images/butterfly.png)<br>
*Butterfly — `#ff0000` (red) conditioned*

![Generated flower](readme_images/flower.png)<br>
*Flower — `#ffff00` (yellow) conditioned*

![Generated bird](readme_images/bird.png)<br>
*Bird — unconditional*

![Generated face](readme_images/face.png)<br>
*Face — unconditional*

### DDIM Denoising Evolution

![DDIM denoising evolution](readme_images/ddim_evolution.png)
