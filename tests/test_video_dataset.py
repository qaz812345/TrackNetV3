import unittest
from unittest.mock import patch

import cv2
import numpy as np

from dataset import Video_IterableDataset


class VideoDatasetTest(unittest.TestCase):
    def windows(self, count, step):
        # Use one-pixel frames so the real reader runs without a video codec.
        with patch('dataset.cv2.VideoCapture') as capture:
            cap = capture.return_value
            cap.get.side_effect = lambda prop: count if prop == cv2.CAP_PROP_FRAME_COUNT else 1
            frame = np.zeros((1, 1, 3), dtype=np.uint8)
            cap.read.side_effect = [(True, frame)] * count + [(False, None)]
            dataset = Video_IterableDataset('video.mp4', seq_len=8, sliding_step=step,
                                            HEIGHT=1, WIDTH=1)
            return [indices[:, 1].tolist() for indices, _ in dataset]

    def test_overlapping_windows_stop_at_last_full_window(self):
        # An extra window starting at 644 puts that frame after 650 in predict.py.
        windows = self.windows(651, step=1)
        self.assertEqual(len(windows), 644)
        for start, indices in enumerate(windows):
            self.assertEqual(indices, list(range(start, start + 8)))

    def test_single_full_window(self):
        self.assertEqual(self.windows(8, step=1), [list(range(8))])

    def test_nonoverlapping_exact_multiple(self):
        self.assertEqual(self.windows(16, step=8), [list(range(8)), list(range(8, 16))])

    def test_nonoverlapping_partial_window_is_padded(self):
        self.assertEqual(self.windows(10, step=8), [list(range(8)), [8] + [9] * 7])

    def test_empty_video(self):
        self.assertEqual(self.windows(0, step=1), [])
