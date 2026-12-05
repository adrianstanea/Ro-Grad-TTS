# Copyright (C) 2021. Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software; you can redistribute it and/or modify
# it under the terms of the MIT License.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# MIT License for more details.

from gradtts_ro.model.utils import fix_len_compatibility

# data parameters
train_filelist_path = '/workspace/local/metadata_SWARA1.0_train.csv'
valid_filelist_path = '/workspace/local/metadata_SWARA1.0_val.csv'
# test_filelist_path = 'resources/filelists/SWARA_1_0/test.txt' # TBD: currently not used
log_dir = 'logs/no_ASCII_conversion'
batch_size = 16


add_blank = True
n_feats = 80
n_spks = 1  # 247 for Libri-TTS filelist and 1 for LJSpeech
spk_emb_dim = 64
n_feats = 80
n_fft = 1024
sample_rate = 22050
hop_length = 256
win_length = 1024
f_min = 0
f_max = 8000

# encoder parameters
n_enc_channels = 192
filter_channels = 768
filter_channels_dp = 256
n_enc_layers = 6
enc_kernel = 3
enc_dropout = 0.1
n_heads = 2
window_size = 4

# decoder parameters
dec_dim = 64
beta_min = 0.05
beta_max = 20.0
pe_scale = 1000  # 1 for `grad-tts-old.pt` checkpoint

# training parameters
checkpoint_path = "/workspace/local/Speech-Backbones/Grad-TTS/logs/no_ASCII_conversion/grad_100.pt" # None
# log_dir = 'logs/new_exp'
test_size = 4
n_epochs = 1001
learning_rate = 1e-4
seed = 37
save_every = 25
out_size = fix_len_compatibility(2*22050//256)

# --- Round 1-3 arms (dissertation repo: docs/ROUND1.md) -------------------------------------
# LEGACY: read only by train_round1.py, the porting-gate reference. Round runs use train_engine.py
# with configs/ (Hydra, validated by gradtts_ro.config.TrainConfig).
# Select with GRADTTS_ARM=round1 | round1_marks | round2_s2. Unset keeps the legacy setup above.
import os as _os

_ARMS = {
    'round1': ('none', 0),          # baseline: stress marks removed, no stress input
    'round1_marks': ('marks', 0),   # arXiv:2603.24116 setup: marks kept as tokens
    'round2_s2': ('factorised', 4), # Round 2 S2: zero-initialised stress embedding, 4 ids (research/26 A15 b)
}
arm = _os.environ.get('GRADTTS_ARM')
if arm and arm not in _ARMS:
    raise ValueError(f'GRADTTS_ARM={arm!r} is not one of {sorted(_ARMS)}')
stress_mode, n_stress = _ARMS[arm] if arm else (None, 0)
if arm:
    _manifests = _os.environ.get('ROUND1_MANIFESTS', '/store/manifests/swara1-round1-f30751f')
    train_filelist_path = f'{_manifests}/train.jsonl'
    valid_filelist_path = f'{_manifests}/val.jsonl'
    log_dir = _os.environ.get('GRADTTS_LOG_DIR', f'/store/runs/gradtts/{arm}')
    checkpoint_path = None
    n_iterations = 1_125_000  # arXiv:2603.24116: 1.125M iterations, batch 16
