# Media

The three images of the repository's README, taken from the
[project page](https://lounesmd.github.io/JEPath/). Their first-person frames are PADoom maps
rendered by ViZDoom with the Freedoom 2 game data it bundles (BSD 3-clause licence,
`LICENSES/BSD-3-Clause-Freedoom.txt`, see `THIRD_PARTY_NOTICES.md`).

## `jepath_comparison.gif`

The project page's opening clip, at the top of the README: a model-free policy and three world
models side by side, what goes in and what comes out. GCIQL/GCBC (no world model: a trained CNN and
an MLP map the image and the goal to an action), DINO-WM_prop (the absolute pose is embedded and
joined to the image tokens; a causal ViT predicts the next latents of both), NWM (a diffusion
transformer generates the next frame through a frozen SD-VAE, over 25 denoising steps) and JEPath
(only images and the action, through a frozen DINOv2; a causal ViT predicts the next latents and
the ego-motion).

* 1600 x 900 pixels, 25 frames per second, 7.6 s, played once (it stops on the full figure).
* Converted from the page's `static/video/methods.mp4` (1920 x 1080) with FFmpeg:
  `ffmpeg -i methods.mp4 -vf "fps=25,scale=1600:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" -loop -1 jepath_comparison.gif`.

## `jepath_method.png`

Figure 1 of the paper, in the README's "How it works": planning with JEPath. From past frames
encoded by a frozen DINOv2, JEPath rolls out candidate action sequences, predicting the next visual
features and ego-motion. Integrated from the current position, the ego-motions give each candidate
path (right); the one ending nearest the goal is executed (bold path).

* 2412 x 621 pixels, the page's `static/img/method.png`.

## `jepath_runs.jpg`

The poster frame of the page's real-run clip, in the README's "Planning examples", linked to the
clip: two JEPath runs on a PADoom map, seen from above, from the same start pressed against a wall
to two goals behind it.

* 1608 x 600 pixels, the page's `static/img/goals_k20_k25_poster.jpg`.
