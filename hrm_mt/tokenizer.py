from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import sentencepiece as spm


SPECIAL_PIECES = {
    "pad": "<pad>",
    "bos": "<s>",
    "eos": "</s>",
    "unk": "<unk>",
    "ko2en": "<ko2en>",
    "en2ko": "<en2ko>",
    "sep": "<sep>",
}


@dataclass(frozen=True)
class TokenIds:
    pad: int
    bos: int
    eos: int
    unk: int
    ko2en: int
    en2ko: int
    sep: int


class TranslationTokenizer:
    def __init__(self, model_path: str | Path) -> None:
        self.model_path = str(model_path)
        self.sp = spm.SentencePieceProcessor(model_file=self.model_path)
        self.ids = TokenIds(
            pad=self.sp.pad_id(),
            bos=self.sp.bos_id(),
            eos=self.sp.eos_id(),
            unk=self.sp.unk_id(),
            ko2en=self.sp.piece_to_id(SPECIAL_PIECES["ko2en"]),
            en2ko=self.sp.piece_to_id(SPECIAL_PIECES["en2ko"]),
            sep=self.sp.piece_to_id(SPECIAL_PIECES["sep"]),
        )
        self._validate()

    def _validate(self) -> None:
        expected = {
            "pad": 0,
            "bos": 1,
            "eos": 2,
            "unk": 3,
        }
        for name, expected_id in expected.items():
            actual = getattr(self.ids, name)
            if actual != expected_id:
                raise ValueError(
                    f"Tokenizer {name}_id={actual}; expected {expected_id}. "
                    "Retrain it with train_tokenizer.py from this project."
                )
        for name in ("ko2en", "en2ko", "sep"):
            token_id = getattr(self.ids, name)
            if token_id == self.ids.unk:
                raise ValueError(f"Missing required tokenizer piece: {SPECIAL_PIECES[name]}")

    @property
    def vocab_size(self) -> int:
        return self.sp.vocab_size()

    def encode(self, text: str) -> list[int]:
        return list(self.sp.encode(text, out_type=int))

    def decode(self, token_ids: Sequence[int]) -> str:
        ignored = {
            self.ids.pad,
            self.ids.bos,
            self.ids.eos,
            self.ids.ko2en,
            self.ids.en2ko,
            self.ids.sep,
        }
        clean = [int(token_id) for token_id in token_ids if int(token_id) not in ignored]
        return self.sp.decode(clean).strip()

    def direction_id(self, direction: str) -> int:
        if direction == "ko2en":
            return self.ids.ko2en
        if direction == "en2ko":
            return self.ids.en2ko
        raise ValueError("direction must be 'ko2en' or 'en2ko'")

    def make_prefix(self, source: str, direction: str, max_source_tokens: int | None = None) -> list[int]:
        source_ids = self.encode(source)
        if max_source_tokens is not None:
            source_ids = source_ids[:max_source_tokens]
        return [self.ids.bos, self.direction_id(direction), *source_ids, self.ids.sep]

    def make_training_example(
        self,
        source: str,
        target: str,
        direction: str,
        max_seq_len: int,
    ) -> tuple[list[int], int] | None:
        """Return full tokens and prefix length, or None if it cannot fit.

        Full sequence: <s> <direction> source <sep> target </s>
        The model consumes full[:-1] and predicts full[1:].
        """
        source_ids = self.encode(source)
        target_ids = self.encode(target)
        prefix = [self.ids.bos, self.direction_id(direction), *source_ids, self.ids.sep]
        full = [*prefix, *target_ids, self.ids.eos]
        if len(full) - 1 > max_seq_len or not target_ids:
            return None
        return full, len(prefix)


def train_sentencepiece(
    input_paths: Iterable[str | Path],
    model_prefix: str | Path,
    vocab_size: int,
    input_sentence_size: int,
    num_threads: int,
) -> None:
    paths = [str(Path(path)) for path in input_paths]
    if not paths:
        raise ValueError("At least one tokenizer input file is required")
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        if path.endswith(".gz"):
            raise ValueError(
                "SentencePiece training expects plain text. Download mtdata without "
                "--compress or decompress the train files first."
            )

    model_prefix = Path(model_prefix)
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=paths,
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        normalization_rule_name="nmt_nfkc",
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        user_defined_symbols=[
            SPECIAL_PIECES["ko2en"],
            SPECIAL_PIECES["en2ko"],
            SPECIAL_PIECES["sep"],
        ],
        byte_fallback=True,
        split_digits=True,
        allow_whitespace_only_pieces=False,
        remove_extra_whitespaces=True,
        input_sentence_size=input_sentence_size,
        shuffle_input_sentence=True,
        train_extremely_large_corpus=True,
        num_threads=num_threads,
        hard_vocab_limit=False,
    )
