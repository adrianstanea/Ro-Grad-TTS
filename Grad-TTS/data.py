# Copyright (C) 2021. Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software; you can redistribute it and/or modify
# it under the terms of the MIT License.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# MIT License for more details.

import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from gradtts_ro.model.utils import fix_len_compatibility
from gradtts_ro.text_processing import cleaned_text_to_sequence, symbols, text_to_phoneme
from gradtts_ro.vocoder.meldataset import mel_spectrogram
from ro_tts_data.contracts import read_manifest_rows
from utils import intersperse, parse_filelist

# Was params.seed (params.py), a constant and not the run seed; kept so the data order stays unchanged (A6). The
# engine's sampler permutes the shuffled rows with the run seed, so each seed still gets its own order.
MANIFEST_SHUFFLE_SEED = 37


def load_audio(filepath):
    """Read a wav as float32 (channels, samples), like torchaudio.load; the NGC image has no torchaudio."""
    audio, sr = sf.read(filepath, dtype='float32', always_2d=True)
    return torch.from_numpy(audio.T.copy()), sr


class TextMelDataset(torch.utils.data.Dataset):
    def __init__(self, filelist_path, phonemizer, add_blank=True,
                 n_fft=1024, n_mels=80, sample_rate=22050,
                 hop_length=256, win_length=1024, f_min=0., f_max=8000, stress_mode=None,
                 speaker_ids=None, stress_labels=None):
        # Round 1-3: `.jsonl` manifests (packages/ro_tts_data in the dissertation repo) carry frozen
        # phonemes from the shared frontend; stress_mode is none | factorised | marks.
        # speaker_ids (R1-spk): speaker -> id (ro_tts_data.speakers.SpeakerMap.index); items then carry 'spk'.
        # stress_labels (S2, research/26 A4 and A15): a loaded ro_tts_frontend.s2_labels.StressLabelStore; each
        # row's factorised stress ids (0-3, 3 unknown) come from its A4′ word labels (tokens unchanged). Every row
        # must be in it.
        self.manifest = str(filelist_path).endswith('.jsonl')
        if self.manifest:
            # A6: rows validated by the shared manifest contract (a bad row is refused, naming <path>:<line>);
            # exclude_unset keeps each dict key-identical to the JSON line (optional keys left out stay out).
            self.filepaths_and_text = [r.model_dump(exclude_unset=True)
                                       for r in read_manifest_rows(Path(filelist_path))]
            self.stress_mode = stress_mode or 'none'
        else:
            if speaker_ids is not None:
                raise ValueError('speaker ids need a .jsonl manifest')
            self.filepaths_and_text = parse_filelist(filelist_path)
            self.stress_mode = None
        self.speaker_ids = speaker_ids
        if speaker_ids is not None:
            unknown = {row['speaker'] for row in self.filepaths_and_text} - speaker_ids.keys()
            if unknown:
                raise ValueError(f'{len(unknown)} speaker(s) of {filelist_path} are not in the speaker map')
        if stress_labels is not None:
            if not self.manifest or self.stress_mode != 'factorised':
                raise ValueError('A4′ stress labels need a .jsonl manifest and stress_mode factorised')
            stress_labels.check_manifest(self.filepaths_and_text)  # a missing utterance raises here
        self.stress_labels = stress_labels
        self.phonemizer = phonemizer
        self.add_blank = add_blank
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.win_length = win_length
        self.f_min = f_min
        self.f_max = f_max
        # A6: a private generator: the same permutation as random.seed(37); random.shuffle(...), global RNG untouched
        random.Random(MANIFEST_SHUFFLE_SEED).shuffle(self.filepaths_and_text)

    def get_pair(self, filepath_and_text):
        if self.manifest:
            from ro_tts_frontend import encode
            row = filepath_and_text
            if self.stress_labels is not None:
                enc = self.stress_labels.encode(row['id'], row['phonemes'], row['text'],
                                                add_blank=self.add_blank, blank_id=len(symbols))
            else:
                enc = encode(row['phonemes'], row['text'], stress_mode=self.stress_mode,
                             add_blank=self.add_blank, blank_id=len(symbols))
            return torch.IntTensor(enc.tokens), self.get_mel(row['audio']), torch.LongTensor(enc.stress)
        filepath, text = filepath_and_text[0], filepath_and_text[1]
        phoneme = self.get_phonemes(text, add_blank=self.add_blank)
        mel = self.get_mel(filepath)
        return (phoneme, mel, None)

    def get_speaker(self, row):
        return torch.LongTensor([self.speaker_ids[row['speaker']]])

    def get_mel(self, filepath):
        audio, sr = load_audio(filepath)
        assert sr == self.sample_rate
        mel = mel_spectrogram(audio, self.n_fft, self.n_mels, self.sample_rate, self.hop_length,
                              self.win_length, self.f_min, self.f_max, center=False).squeeze()
        return mel

    def get_phonemes(self, text, add_blank=True):
        phoneme = text_to_phoneme(text, self.phonemizer)
        phoneme = cleaned_text_to_sequence(phoneme)
        if self.add_blank:
            phoneme = intersperse(phoneme, len(symbols))  # add a blank token, whose id number is len(symbols)
        phoneme = torch.IntTensor(phoneme)
        return phoneme

    def __getitem__(self, index):
        phoneme, mel, stress = self.get_pair(self.filepaths_and_text[index])
        item = {'y': mel, 'x': phoneme}
        if stress is not None:
            item['stress'] = stress
        if self.speaker_ids is not None:
            item['spk'] = self.get_speaker(self.filepaths_and_text[index])
        return item

    def __len__(self):
        return len(self.filepaths_and_text)

    def sample_test_batch(self, size):
        idx = np.random.choice(range(len(self)), size=size, replace=False)
        test_batch = []
        for index in idx:
            test_batch.append(self.__getitem__(index))
        return test_batch


class TextMelBatchCollate:
    def __call__(self, batch):
        B = len(batch)
        y_max_length = max([item['y'].shape[-1] for item in batch])
        y_max_length = fix_len_compatibility(y_max_length)
        x_max_length = max([item['x'].shape[-1] for item in batch])
        n_feats = batch[0]['y'].shape[-2]

        y = torch.zeros((B, n_feats, y_max_length), dtype=torch.float32)
        x = torch.zeros((B, x_max_length), dtype=torch.long)
        has_stress = 'stress' in batch[0]
        stress = torch.zeros((B, x_max_length), dtype=torch.long) if has_stress else None
        y_lengths, x_lengths = [], []
        has_spk = 'spk' in batch[0]

        for i, item in enumerate(batch):
            y_, x_ = item['y'], item['x']
            y_lengths.append(y_.shape[-1])
            x_lengths.append(x_.shape[-1])
            y[i, :, :y_.shape[-1]] = y_
            x[i, :x_.shape[-1]] = x_
            if has_stress:
                stress[i, :item['stress'].shape[-1]] = item['stress']

        y_lengths = torch.LongTensor(y_lengths)
        x_lengths = torch.LongTensor(x_lengths)
        out = {'x': x, 'x_lengths': x_lengths, 'y': y, 'y_lengths': y_lengths}
        if has_stress:
            out['stress'] = stress
        if has_spk:
            out['spk'] = torch.cat([item['spk'] for item in batch])
        return out


class TextMelSpeakerDataset(torch.utils.data.Dataset):
    def __init__(self, filelist_path, phonemizer, add_blank=True,
                 n_fft=1024, n_mels=80, sample_rate=22050,
                 hop_length=256, win_length=1024, f_min=0., f_max=8000):
        super().__init__()
        self.filelist = parse_filelist(filelist_path, split_char='|')
        self.phonemizer = phonemizer
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.win_length = win_length
        self.f_min = f_min
        self.f_max = f_max
        self.add_blank = add_blank
        random.Random(MANIFEST_SHUFFLE_SEED).shuffle(self.filelist)  # A6, as TextMelDataset

    def get_triplet(self, line):
        filepath, text, speaker = line[0], line[1], line[2]
        phoneme = self.get_phoneme(text, add_blank=self.add_blank)
        mel = self.get_mel(filepath)
        speaker = self.get_speaker(speaker)
        return (phoneme, mel, speaker)

    def get_mel(self, filepath):
        audio, sr = load_audio(filepath)
        assert sr == self.sample_rate
        mel = mel_spectrogram(audio, self.n_fft, self.n_mels, self.sample_rate, self.hop_length,
                              self.win_length, self.f_min, self.f_max, center=False).squeeze()
        return mel

    def get_phoneme(self, text, add_blank=True):
        phoneme = text_to_phoneme(text, self.phonemizer)
        phoneme = cleaned_text_to_sequence(phoneme)
        if self.add_blank:
            phoneme = intersperse(phoneme, len(symbols))  # add a blank token, whose id number is len(symbols)
        phoneme = torch.IntTensor(phoneme)
        return phoneme

    def get_speaker(self, speaker):
        speaker = torch.LongTensor([int(speaker)])
        return speaker

    def __getitem__(self, index):
        phoneme, mel, speaker = self.get_triplet(self.filelist[index])
        item = {'y': mel, 'x': phoneme, 'spk': speaker}
        return item

    def __len__(self):
        return len(self.filelist)

    def sample_test_batch(self, size):
        idx = np.random.choice(range(len(self)), size=size, replace=False)
        test_batch = []
        for index in idx:
            test_batch.append(self.__getitem__(index))
        return test_batch


class TextMelSpeakerBatchCollate:
    def __call__(self, batch):
        B = len(batch)
        y_max_length = max([item['y'].shape[-1] for item in batch])
        y_max_length = fix_len_compatibility(y_max_length)
        x_max_length = max([item['x'].shape[-1] for item in batch])
        n_feats = batch[0]['y'].shape[-2]

        y = torch.zeros((B, n_feats, y_max_length), dtype=torch.float32)
        x = torch.zeros((B, x_max_length), dtype=torch.long)
        y_lengths, x_lengths = [], []
        spk = []

        for i, item in enumerate(batch):
            y_, x_, spk_ = item['y'], item['x'], item['spk']
            y_lengths.append(y_.shape[-1])
            x_lengths.append(x_.shape[-1])
            y[i, :, :y_.shape[-1]] = y_
            x[i, :x_.shape[-1]] = x_
            spk.append(spk_)

        y_lengths = torch.LongTensor(y_lengths)
        x_lengths = torch.LongTensor(x_lengths)
        spk = torch.cat(spk, dim=0)
        return {'x': x, 'x_lengths': x_lengths, 'y': y, 'y_lengths': y_lengths, 'spk': spk}
