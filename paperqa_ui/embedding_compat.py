"""Cancellation fix for the executor handoff in installed LiteLLM 1.71.2."""

import asyncio
import contextvars
from functools import partial, wraps
import importlib
from importlib.metadata import version


async def executor_handoff(factory):
    pending = asyncio.get_running_loop().run_in_executor(None, factory)
    try:
        return await asyncio.shield(pending)
    except BaseException:
        # A cancelled asyncio Future normally discards its thread's return value.
        # Here that value can be an unstarted provider coroutine. Close it rather
        # than leaking it, or sending a request after its caller has cancelled.
        def discard(done):
            try:
                result = done.result()
            except BaseException:
                return
            if asyncio.iscoroutine(result):
                result.close()
        pending.add_done_callback(discard)
        raise


def install_embedding_fix():
    import litellm
    module = importlib.import_module("litellm.main")
    if getattr(module, "_paperqa_ui_embedding_fix", False):
        return
    if version("litellm") != "1.71.2":
        raise RuntimeError("Review paperqa_ui/embedding_compat.py when upgrading LiteLLM.")
    original = module.aembedding.__wrapped__

    @wraps(original)
    async def cancel_safe_aembedding(*args, **kwargs):
        model = args[0] if args else kwargs["model"]
        kwargs["aembedding"] = True
        provider = None
        try:
            function = partial(module.embedding, *args, **kwargs)
            context = contextvars.copy_context()
            _, provider, _, _ = module.get_llm_provider(model=model, api_base=kwargs.get("api_base"))
            result = await executor_handoff(partial(context.run, function))
            if isinstance(result, dict):
                response = module.EmbeddingResponse(**result)
            elif isinstance(result, module.EmbeddingResponse):
                response = result
            elif asyncio.iscoroutine(result):
                response = await result
            else:
                response = None
            if isinstance(response, module.EmbeddingResponse) and hasattr(response, "_hidden_params"):
                response._hidden_params["custom_llm_provider"] = provider
            if response is None:
                raise ValueError("Unable to get Embedding Response. Please pass a valid llm_provider.")
            return response
        except Exception as error:
            raise module.exception_type(model=model, custom_llm_provider=provider or "openai",
                original_exception=error, completion_kwargs=args, extra_kwargs=kwargs)

    # Keep LiteLLM's normal caching/logging/retry/cost decorator. The function name
    # stays aembedding because the decorator uses it to select embedding behavior.
    module.aembedding = module.client(cancel_safe_aembedding)
    litellm.aembedding = module.aembedding
    module._paperqa_ui_embedding_fix = True
