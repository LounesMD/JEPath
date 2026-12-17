# Media

## `jepath_teaser.png`

Figure 1 of the paper, shown at the top of the repository's README: planning with JEPath. From past
frames encoded by a frozen DINOv2, JEPath rolls out candidate action sequences, predicting the next
visual features and ego-motion. Integrated from the current position, the ego-motions give each
candidate path (right); the one ending nearest the goal is executed (bold path).

* 1625 x 430 pixels, rendered from the paper's figure source.
* The first-person frames are PADoom maps rendered by ViZDoom with the Freedoom 2 game data it
  bundles (BSD 3-clause licence, `LICENSES/BSD-3-Clause-Freedoom.txt`, see
  `THIRD_PARTY_NOTICES.md`).
