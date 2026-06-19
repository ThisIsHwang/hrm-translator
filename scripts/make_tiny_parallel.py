#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

pairs = [
    ("Hello.", "안녕하세요."),
    ("Thank you very much.", "정말 감사합니다."),
    ("The weather is nice today.", "오늘 날씨가 좋습니다."),
    ("I am studying machine translation.", "저는 기계 번역을 공부하고 있습니다."),
    ("This model uses recurrent computation.", "이 모델은 순환 계산을 사용합니다."),
    ("Please open the window.", "창문을 열어 주세요."),
    ("Where is the train station?", "기차역은 어디에 있나요?"),
    ("The experiment runs on one GPU.", "이 실험은 GPU 한 장에서 실행됩니다."),
] * 32

out = Path("data/raw/tiny")
out.mkdir(parents=True, exist_ok=True)
for split, subset in (("train", pairs[:-16]), ("valid", pairs[-16:])):
    with (out / f"{split}.eng").open("w", encoding="utf-8") as e, (
        out / f"{split}.kor"
    ).open("w", encoding="utf-8") as k:
        for eng, kor in subset:
            e.write(eng + "\n")
            k.write(kor + "\n")
print(out.resolve())
