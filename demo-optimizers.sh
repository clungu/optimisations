#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
else
    python=python3
fi

MPLBACKEND=Agg "$python" - <<'PY'
import base64
from io import BytesIO
from pathlib import Path
import re

from jax.example_libraries.optimizers import sgd, adam, rmsprop, adagrad, nesterov, adamax
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image

from optimisations.animations import animate
from optimisations.figures import Figure
from optimisations.functions import himmelblau
from optimisations.optimizers import optimize_multi

# Allow large to_jshtml() output so dense animations are not truncated (value in MB).
plt.rcParams["animation.embed_limit"] = 500

frame_count = 100
interval = 50

optimisations = (
    optimize_multi(himmelblau())
        .using([
            (sgd(step_size=0.01), {"name": "sgd", "derivatives_based": True}),
            (adam(step_size=0.01), {"name": "adam", "derivatives_based": True}),
            (rmsprop(step_size=0.1), {"name": "rmsprop", "derivatives_based": True}),
            (adagrad(step_size=0.5), {"name": "adagrad", "derivatives_based": True}),
            (nesterov(step_size=0.001, mass=0.9), {"name": "nesterov", "derivatives_based": True}),
            (adamax(step_size=0.3), {"name": "adamax", "derivatives_based": True}),
        ])
        .start_from([-1., 1.])
        .tolist()
)

# Pre-compute every frame's points, then render a box that contains all of them
# (plus a margin), so no trajectory ever leaves the drawn function surface.
for optimisation in optimisations:
    optimisation.update(frame_count)
points = np.array([
    np.asarray(optimisation._get_params(state), dtype=float)
    for optimisation in optimisations
    for state in optimisation.history
])
lower, upper = points.min(axis=0), points.max(axis=0)
center = (lower + upper) / 2
half_size = max((upper - lower).max() / 2 * 1.25, 0.5)  # 25% margin, square box
domain = [(center[0] - half_size, center[0] + half_size), (center[1] - half_size, center[1] + half_size)]
print(f"Rendering domain: x={domain[0]}, y={domain[1]}")

video = animate(
    optimisations,
    frames=frame_count,
    interval=interval,
    figure=Figure(
        fig=plt.figure(figsize=(13, 5)),
        contour_log_scale=False,
        angle=45+90,
        domain=domain,  # or a fixed box, e.g. [(-4, -1), (0, 4)]
        zoom_factor=0,  # zoom shrinks the domain further, so keep 0 with a fitted domain
    ),
    output='js',
)

encoded_frames = re.findall(
    r'frames\[\d+\] = "data:image/png;base64,([^"]+)"', video
)
if len(encoded_frames) != frame_count:
    raise ValueError(f'Expected {frame_count} animation frames, found {len(encoded_frames)}')

frames = []
for encoded_frame in encoded_frames:
    with Image.open(BytesIO(base64.b64decode(encoded_frame.replace('\\\n', '')))) as image:
        width = 900
        height = round(image.height * width / image.width)
        frames.append(
            image.convert('RGB')
                 .resize((width, height), Image.Resampling.LANCZOS)
                 .quantize(colors=128)
        )

path = Path('output/himmelblau-optimizers.gif')
path.parent.mkdir(exist_ok=True)
frames[0].save(
    path, save_all=True, append_images=frames[1:],
    duration=interval, loop=0, optimize=True, disposal=1,
)
print(f'\nSaved {path} ({path.stat().st_size:,} bytes)')
PY
