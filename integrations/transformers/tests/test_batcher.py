"""The batcher, with a model that only counts."""

import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from kapsl_managed_adapter import Cancellation, ErrorCode, Failure
from kapsl_transformers_adapter.batcher import MAX_BATCH_TEXTS, Batcher, batch_shapes


def text(length, value=1):
    return {"input_ids": [value] * length}


class Model:
    """Answers each text with its value and length. A test can hold it."""

    def __init__(self):
        self.batches = []
        self.started = threading.Event()
        self.go = threading.Event()
        self.go.set()

    def __call__(self, batch):
        self.batches.append([len(features["input_ids"]) for features in batch])
        self.started.set()
        assert self.go.wait(10)
        if any(features["input_ids"][0] == 666 for features in batch):
            raise RuntimeError("the model exploded")
        return np.array([[features["input_ids"][0], len(features["input_ids"])] for features in batch], np.float32)


class ShapesTest(unittest.TestCase):
    def test_the_largest_batches(self):
        for tokens, length, shapes in (
            (16384, 512, [(32, 512), (256, 64)]),
            (8192, 8192, [(1, 8192), (256, 32)]),
            (600, 512, [(1, 512), (256, 2)]),
            (100, 50, [(2, 50), (100, 1)]),
            (16384, 32, [(256, 32)]),
        ):
            with self.subTest(tokens=tokens, length=length):
                self.assertEqual(batch_shapes(tokens, length), shapes)
                self.assertTrue(all(texts * each <= tokens for texts, each in shapes))


class BatcherTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = Model()
        self.thread = ThreadPoolExecutor(1)
        self.addCleanup(self.thread.shutdown)
        # A failed test must not leave the thread waiting.
        self.addCleanup(self.model.go.set)

    def batcher(self, tokens=64):
        return Batcher(self.model, self.thread, tokens)

    async def hold(self, batcher):
        """Starts a request and returns while its batch runs."""
        self.model.go.clear()
        first = asyncio.ensure_future(batcher.run([text(1)], Cancellation()))
        await asyncio.get_running_loop().run_in_executor(None, self.model.started.wait, 10)
        return first

    async def test_rows_come_back_in_order(self):
        lengths = [3, 9, 1, 7, 2]
        rows = await self.batcher(16).run([text(n, i) for i, n in enumerate(lengths)], Cancellation())
        self.assertEqual(rows.tolist(), [[i, n] for i, n in enumerate(lengths)])

    async def test_a_batch_stays_within_the_budget_counting_padding(self):
        lengths = [5, 1, 8, 3, 16, 2, 2, 7, 11]
        await self.batcher(16).run([text(n) for n in lengths], Cancellation())
        self.assertEqual(sorted(n for batch in self.model.batches for n in batch), sorted(lengths))
        for batch in self.model.batches:
            self.assertLessEqual(len(batch) * max(batch), 16)

    async def test_a_batch_has_at_most_so_many_texts(self):
        await self.batcher(4096).run([text(1 + index % 2) for index in range(MAX_BATCH_TEXTS + 5)], Cancellation())
        self.assertEqual([len(batch) for batch in self.model.batches], [MAX_BATCH_TEXTS, 5])

    async def test_requests_that_wait_share_the_next_batch(self):
        batcher = self.batcher()
        first = await self.hold(batcher)
        others = [asyncio.ensure_future(batcher.run([text(2, i)], Cancellation())) for i in range(5)]
        await asyncio.sleep(0)
        self.assertEqual(batcher.waiting, 5)
        self.model.go.set()
        await first
        self.assertEqual([row[0][0] for row in await asyncio.gather(*others)], [0, 1, 2, 3, 4])
        self.assertEqual(self.model.batches, [[1], [2] * 5])
        self.assertEqual(batcher.last_batch_size, 5)

    async def test_the_oldest_text_always_goes_next(self):
        batcher = self.batcher(16)
        first = await self.hold(batcher)
        long = asyncio.ensure_future(batcher.run([text(16)], Cancellation()))
        await asyncio.sleep(0)
        short = asyncio.ensure_future(batcher.run([text(1)] * 20, Cancellation()))
        await asyncio.sleep(0)
        self.model.go.set()
        await asyncio.gather(first, long, short)
        self.assertEqual(self.model.batches[1], [16])

    async def test_an_error_reaches_every_request_of_the_batch_and_no_other(self):
        batcher = self.batcher(8)
        first = await self.hold(batcher)
        bad = asyncio.ensure_future(batcher.run([text(8, 666), text(8)], Cancellation()))
        good = asyncio.ensure_future(batcher.run([text(8)], Cancellation()))
        await asyncio.sleep(0)
        self.model.go.set()
        await first
        with self.assertRaisesRegex(RuntimeError, "exploded"):
            await bad
        self.assertEqual((await good).tolist(), [[1, 8]])
        # The rest of the failed request did not run.
        self.assertEqual(len(self.model.batches), 3)

    async def test_a_cancelled_request_that_waits_never_runs(self):
        batcher = self.batcher()
        first = await self.hold(batcher)
        cancel = Cancellation()
        waiting = asyncio.ensure_future(batcher.run([text(3)], cancel))
        await asyncio.sleep(0)
        cancel.cancel()
        with self.assertRaises(Failure) as raised:
            # The running batch has none of its texts, so it does not wait.
            await asyncio.wait_for(waiting, 5)
        self.assertIs(raised.exception.code, ErrorCode.CANCELLED)
        self.model.go.set()
        await first
        self.assertEqual(self.model.batches, [[1]])

    async def test_a_cancelled_request_that_runs_ends_with_its_batch(self):
        batcher = self.batcher(4)
        self.model.go.clear()
        cancel = Cancellation()
        request = asyncio.ensure_future(batcher.run([text(4)] * 3, cancel))
        await asyncio.get_running_loop().run_in_executor(None, self.model.started.wait, 10)
        cancel.cancel()
        await asyncio.sleep(0.05)
        self.assertFalse(request.done())
        self.model.go.set()
        with self.assertRaises(Failure):
            await request
        self.assertEqual(self.model.batches, [[4]])
        # And the batcher goes on.
        self.assertEqual((await batcher.run([text(2)], Cancellation())).tolist(), [[1, 2]])

    async def test_a_request_cancelled_before_it_starts(self):
        cancel = Cancellation()
        cancel.cancel()
        with self.assertRaises(Failure):
            await self.batcher().run([text(1)], cancel)
        self.assertEqual(self.model.batches, [])


if __name__ == "__main__":
    unittest.main()
