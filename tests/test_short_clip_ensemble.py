import unittest
from unittest.mock import patch

import numpy as np
import torch

from dataset import Video_IterableDataset
from utils.general import average_tail_frame, use_padded_windows


class ShortClipEnsembleTest(unittest.TestCase):
    def test_single_window_keeps_every_heatmap_peak(self):
        # One 8-frame window contributes exactly one heatmap to each frame.
        for offset in range(1, 8):
            aligned = torch.zeros(8, 3, 3)
            aligned[7 - offset, 1, 1] = 1
            heatmap = average_tail_frame(aligned, 1, offset)
            self.assertEqual(heatmap[1, 1].item(), 1)

    def test_tail_matches_direct_average_of_covering_windows(self):
        for length in (8, 16):
            for count in (2, length - 2, length - 1, length + 1):
                # Give each prediction a distinct (x, y) pair.
                windows = torch.arange(count * length * 2).float().reshape(count, length, 2)
                pad = torch.zeros(length - 1, length, 2)
                buffer = torch.cat((pad, windows, pad))
                for offset in range(1, length):
                    frame = count - 1 + offset
                    expected = torch.stack([
                        window[frame - start] for start, window in enumerate(windows)
                        if start <= frame < start + length
                    ]).mean(0)
                    aligned = buffer[frame + torch.arange(length), torch.arange(length - 1, -1, -1)]
                    actual = average_tail_frame(aligned, count, offset)
                    torch.testing.assert_close(actual, expected)

    def test_padding_depends_on_the_model_window_length(self):
        for mode in ('weight', 'average'):
            self.assertTrue(use_padded_windows(mode, 7, 8))
            self.assertFalse(use_padded_windows(mode, 8, 8))
            self.assertTrue(use_padded_windows(mode, 8, 16))
            self.assertFalse(use_padded_windows(mode, 16, 16))
        self.assertTrue(use_padded_windows('nonoverlap', 32, 8))

    @patch('dataset.cv2.VideoCapture')
    def test_single_frame_after_background_sampling(self, capture):
        # The decoder has reached EOF and cannot seek back until reopened.
        cap = capture.return_value
        frame = np.ones((1, 1, 3), dtype=np.uint8)
        cap.get.return_value = 1

        def read():
            yield True, frame
            if cap.open.called:
                yield True, frame
            yield False, None

        cap.read.side_effect = read()
        dataset = Video_IterableDataset('clip.mp4', seq_len=8, sliding_step=8,
                                        bg_mode='concat', HEIGHT=1, WIDTH=1)
        windows = list(dataset)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0][0][:, 1].tolist(), [0] * 8)
