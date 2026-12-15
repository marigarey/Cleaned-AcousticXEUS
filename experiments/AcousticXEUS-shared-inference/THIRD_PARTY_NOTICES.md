# Third-party notices

## PhoneticXEUS

- Project: PhoneticXEUS, “An Empirical Recipe for Universal Phone Recognition”
- Authors: Shikhar Bharadwaj, Chin-Jou Li, Kwanghee Choi, Eunjung Yeo, William
  Chen, Shinji Watanabe, and David R. Mortensen
- Source: <https://github.com/changelinglab/PhoneticXeus>
- Model: <https://huggingface.co/changelinglab/PhoneticXeus>
- Paper: <https://arxiv.org/abs/2603.29042>
- Hugging Face correction revision:
  `3a8d860fa68f8936ceb4196651221215bab9dae4`
- Corresponding upstream correction source revision:
  `42c114917e669d979252cb9c30eec186135d9d0b`
- `model.safetensors` identity:
  SHA-256 `ad58bf20a60e9d0380327bd8b2d0e8e90a9b8de2adccbfb479f9b21ea85eda18`,
  2,300,089,432 bytes
- License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0
  International (CC BY-NC-SA 4.0), as declared by the upstream source and model
  repository.

The pretrained weights, remote implementation, vendored `pxeus` source,
configuration, and IPA vocabulary retain upstream terms. In particular, the
license restricts use to noncommercial purposes and applies share-alike
conditions to adaptations. They are downloaded into ignored caches and are not
relicensed or redistributed under AcousticXEUS's MIT license.

## PanPhon

- Source: <https://github.com/dmort27/panphon>
- Version: 0.22.2
- License: MIT

PanPhon supplies IPA segmentation and the 21-dimensional articulatory feature
distance used by the reproduced upstream PFER/FED metrics.
