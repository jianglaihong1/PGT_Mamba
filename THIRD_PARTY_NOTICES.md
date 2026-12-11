# Third-party notices

This repository is a compact extraction and refactoring of the final PGT-Mamba
pipeline. The following upstream contributions remain attributed separately.

## SleePyCo

Source: https://github.com/GIST-AILAB/SleePyCo

Copyright (c) 2023 GIST-AILAB. MIT license, reproduced in
`licenses/SleePyCo-LICENSE`.

The EDF preprocessing, six augmentations, subject-window protocol and historical
training conventions originate from the project's SleePyCo integration.
Data handling and augmentations remain in `prepare_data.py`, `pgtmamba/data.py`
and `pgtmamba/augment.py`. The stage controller in `pgtmamba/engine.py` has been
reorganized locally while preserving the archived training behavior. This
implementation change does not remove the attribution of retained components
or the methodological influence of the pretraining/downstream-training design.
No SleePyCo backbone or teacher model is distributed here.

## SupContrast

Source: https://github.com/HobbitLong/SupContrast

Copyright (c) 2020 Yonglong Tian. BSD-2-Clause license, reproduced in
`licenses/SupContrast-LICENSE`.

`pgtmamba/losses.py::supcon` is a reduced two-view, supervised, all-anchor
implementation adapted from SupContrast through the existing training pipeline.
Unsupervised and arbitrary-mask modes have been removed.

## Mamba

Source: https://github.com/state-spaces/mamba

Copyright (c) 2023 Tri Dao, Albert Gu. Apache-2.0 license, reproduced in
`licenses/Mamba-LICENSE`.

The selective-scan organization in `pgtmamba/model.py::GuidedMamba` is adapted
from Mamba. PGTMamba replaces the step-size path with content and physiology
MLPs and removes inference caching and alternate fast paths. The compiled
selective-scan kernel is supplied by the external `mamba-ssm` dependency,
not copied into this repository.

`causal-conv1d` (https://github.com/Dao-AILab/causal-conv1d), PyTorch, NumPy,
SciPy, einops, MNE and pyEDFlib are external dependencies; their installed
distributions retain their own licenses. Data and pretrained weights are not
included and are not licensed by this repository.

The root MIT license covers project additions. It does not replace the
licenses or notices applicable to these third-party portions.
