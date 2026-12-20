import unittest
from stream import TrackStore, parse_source, color_discrepancy


class StoreTests(unittest.TestCase):
    def test_expiration(self):
        store = TrackStore(ttl=3)
        store.touch(1, 0)
        store.expire(4)
        self.assertFalse(store.tracks)

    def test_capacity_and_samples(self):
        store = TrackStore(capacity=2, samples=2)
        track = store.touch(1, 0)
        track['readings'].extend([1, 2, 3])
        self.assertEqual(list(track['readings']), [2, 3])
        store.touch(2, 1)
        store.touch(3, 2)
        self.assertEqual(set(store.tracks), {2, 3})

    def test_source(self):
        self.assertEqual(parse_source('0'), 0)
        self.assertEqual(parse_source('road.mp4'), 'road.mp4')

    def test_color_discrepancy(self):
        self.assertIsNone(color_discrepancy(['red', 'red'], 'blue'))
        self.assertIsNone(color_discrepancy(['red', 'blue', 'green'], 'white'))
        self.assertEqual(color_discrepancy(['red'] * 3, 'blue'), 'red')
        self.assertIsNone(color_discrepancy(['red'] * 3, 'red'))
