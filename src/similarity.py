"""Show each generated image beside its closest training image by RGB error."""

import torch
from PIL import Image, ImageDraw


@torch.no_grad()
def save_similarity_preview(pixels, dataset, output):
    """RGB similarity is 1 - RMSE on [0, 1] pixels; 1 means identical.

    Check horizontal flips too. This simple score is not proof of novelty.
    """
    queries = pixels.float() / 255
    size = pixels.shape[-1]
    if not len(dataset):
        raise ValueError('similarity dataset contains no images')
    best_errors = torch.full((len(pixels),), float('inf'))
    best_indices = [0] * len(pixels)
    best_flips = [False] * len(pixels)
    for start in range(0, len(dataset), 32):
        refs = []
        for index in range(start, min(start + 32, len(dataset))):
            tensor, _ = dataset[index]
            if tensor.shape != (3, size, size):
                raise ValueError(f'reference size must match generation ({size}x{size}): '
                                 f'{dataset.image_files[index]}')
            refs.append((tensor + 1) / 2)
        refs = torch.stack(refs)
        for sample, query in enumerate(queries):
            for flipped in (False, True):
                candidates = refs.flip(-1) if flipped else refs
                errors = (candidates - query).square().mean((1, 2, 3)).sqrt()
                error, index = errors.min(dim=0)
                if error < best_errors[sample]:
                    best_errors[sample] = error
                    best_indices[sample] = start + index.item()
                    best_flips[sample] = flipped

    cell = max(size, 160)
    row_height = cell + 38
    grid = Image.new('RGB', (cell * 2, len(pixels) * row_height), 'white')
    draw = ImageDraw.Draw(grid)
    for sample, pixels_sample in enumerate(pixels):
        y = sample * row_height
        generated = Image.fromarray(pixels_sample.permute(1, 2, 0).numpy())
        grid.paste(generated.resize((cell, cell)), (0, y))
        with Image.open(dataset.image_files[best_indices[sample]]) as source:
            reference = source.convert('RGB')
            if best_flips[sample]:
                reference = reference.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            grid.paste(reference.resize((cell, cell)), (cell, y))
        similarity = 1 - best_errors[sample].item()
        draw.text((4, y + cell + 3), f'Generated #{sample + 1}', fill='black')
        draw.text((cell + 4, y + cell + 3), 'Closest training image', fill='black')
        draw.text((cell + 4, y + cell + 18), f'RGB similarity: {similarity:.3f}', fill='black')
        print(f'Sample {sample + 1}: RGB similarity {similarity:.3f} (1 = identical)', flush=True)
    image_path = output.with_name(output.stem + '_similarity.png')
    grid.save(image_path)
    print(f'Similarity preview: {image_path}', flush=True)
