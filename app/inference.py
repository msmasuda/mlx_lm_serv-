from collections.abc import Generator, Iterable
from dataclasses import dataclass

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from app.schemas import ChatMessage


@dataclass
class GenerationResult:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int


class InferenceEngine:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self._tokenizer = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        self._model, self._tokenizer = load(self.model_name)

    def _messages_to_prompt(self, messages: Iterable[ChatMessage]) -> str:
        chat = [{"role": m.role, "content": m.content} for m in messages]
        return self._tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=False,
        )

    def _stream(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Generator:
        sampler = make_sampler(
            temperature,
            top_p,
            min_p=0.0,
            min_tokens_to_keep=1,
        )
        return stream_generate(
            self._model,
            self._tokenizer,
            prompt,
            max_tokens=max_tokens,
            sampler=sampler,
        )

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> GenerationResult:
        prompt = self._messages_to_prompt(messages)
        text = ""
        finish_reason = "stop"
        prompt_tokens = 0
        completion_tokens = 0

        for response in self._stream(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        ):
            text += response.text
            prompt_tokens = response.prompt_tokens
            completion_tokens = response.generation_tokens
            if response.finish_reason is not None:
                finish_reason = response.finish_reason

        return GenerationResult(
            text=text,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def stream(
        self,
        messages: list[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Generator:
        prompt = self._messages_to_prompt(messages)
        return self._stream(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
