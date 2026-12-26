"""Exercise the real LiteLLM wrapper with synthetic, network-blocked providers."""

import asyncio
import gc
import importlib
import importlib.util
import os
import socket
import threading
import unittest
from unittest.mock import patch
import warnings


@unittest.skipUnless(importlib.util.find_spec("litellm"), "Install LiteLLM")
class EmbeddingCancellationTests(unittest.TestCase):
    def test_cancelled_thread_result_is_closed_without_starting_provider(self):
        with asyncio.Runner() as runner, patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True"}), \
             patch.object(socket.socket, "connect", side_effect=AssertionError("No network")) as network:
            from paperqa_ui.embedding_compat import install_embedding_fix
            install_embedding_fix()
            module = importlib.import_module("litellm.main")
            started, release, finished = threading.Event(), threading.Event(), threading.Event()
            invoked = []

            async def provider():
                invoked.append(True)
                return module.EmbeddingResponse(model="text-embedding-3-small", data=[], usage={"prompt_tokens": 0, "total_tokens": 0})

            def factory(*args, **kwargs):
                started.set()
                release.wait(timeout=5)
                result = provider()
                finished.set()
                return result

            async def cancel():
                task = asyncio.create_task(module.aembedding.__wrapped__(model="text-embedding-3-small", input=["synthetic"]))
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 5))
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                finally:
                    release.set()
                self.assertTrue(await asyncio.to_thread(finished.wait, 5))
                # Let the executor completion callback discard its unstarted result.
                for _ in range(5):
                    await asyncio.sleep(0)

            with warnings.catch_warnings(record=True) as captured, patch.object(module, "embedding", side_effect=factory):
                warnings.simplefilter("always", RuntimeWarning)
                runner.run(cancel())
                gc.collect()
            self.assertFalse(invoked)
            self.assertFalse([w for w in captured if "never awaited" in str(w.message)])
            self.assertEqual(network.call_count, 0)

    def test_successful_provider_response_still_passes_through_real_decorator(self):
        with asyncio.Runner() as runner, patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True"}), \
             patch.object(socket.socket, "connect", side_effect=AssertionError("No network")) as network:
            from paperqa_ui.embedding_compat import install_embedding_fix
            install_embedding_fix()
            module = importlib.import_module("litellm.main")
            completed = []

            async def provider():
                completed.append(True)
                return module.EmbeddingResponse(model="text-embedding-3-small", data=[{"embedding": [0.1, 0.2], "index": 0, "object": "embedding"}], usage={"prompt_tokens": 1, "total_tokens": 1})

            with patch.object(module, "embedding", side_effect=lambda *args, **kwargs: provider()):
                result = runner.run(module.aembedding(model="text-embedding-3-small", input=["synthetic"], api_key="offline-placeholder"))
            self.assertEqual(result.data[0]["embedding"], [0.1, 0.2])
            self.assertEqual(completed, [True])
            self.assertEqual(network.call_count, 0)
