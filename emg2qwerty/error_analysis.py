"""Error breakdowns shared by every experiment: S/D/I, per-hand CER and the
character confusion matrix.

Error types use the usual ASR meaning, from the model's point of view:

- substitution: a target character was predicted as a different character
- deletion: a target character is missing from the prediction
- insertion: the prediction has an extra character

The alignment is the same one ``emg2qwerty.metrics.CharacterErrorRates`` uses
(``Levenshtein.editops(prediction, target)``), so the total CER here equals the
``val/CER`` logged during training. Note that the training logs' ``IER`` and
``DER`` are swapped relative to these names: ``editops(prediction, target)``
describes how to edit the *prediction* into the target, so its ``insert`` ops
are characters the model missed (deletions here) and its ``delete`` ops are
extra predicted characters (insertions here).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import Levenshtein

from emg2qwerty.hand_map import GROUPS, hand_of

SUB, DEL, INS = "substitution", "deletion", "insertion"
ERROR_TYPES = (SUB, DEL, INS)


def edit_ops(prediction: str, target: str) -> list[tuple[str, str | None, str | None]]:
    """Errors as ``(type, target_char, predicted_char)``.

    ``target_char`` is None for insertions, ``predicted_char`` is None for
    deletions."""
    ops: list[tuple[str, str | None, str | None]] = []
    for op, spos, dpos in Levenshtein.editops(prediction, target):
        if op == "replace":
            ops.append((SUB, target[dpos], prediction[spos]))
        elif op == "insert":
            ops.append((DEL, target[dpos], None))
        elif op == "delete":
            ops.append((INS, None, prediction[spos]))
        else:  # pragma: no cover
            raise ValueError(f"Unknown edit op {op!r}")
    return ops


def matched_chars(prediction: str, target: str) -> Counter[str]:
    """Target characters the prediction got right, under the same alignment."""
    matches: Counter[str] = Counter()
    for tag, _, _, j1, j2 in Levenshtein.opcodes(prediction, target):
        if tag == "equal":
            matches.update(target[j1:j2])
    return matches


@dataclass
class ErrorSummary:
    target_chars: int = 0
    counts: Counter[str] = field(default_factory=Counter)  # error type -> count
    target_chars_by_hand: Counter[str] = field(default_factory=Counter)
    errors_by_hand: dict[str, Counter[str]] = field(
        default_factory=lambda: {g: Counter() for g in GROUPS}
    )
    substitutions: Counter[tuple[str, str]] = field(default_factory=Counter)
    deletions: Counter[str] = field(default_factory=Counter)  # by target char
    matches: Counter[str] = field(default_factory=Counter)  # by target char

    @property
    def errors(self) -> int:
        return sum(self.counts[t] for t in ERROR_TYPES)

    @property
    def cer(self) -> float:
        return 100.0 * self.errors / self.target_chars if self.target_chars else 0.0

    def rate(self, error_type: str) -> float:
        """Errors of one type as a % of target characters (adds up to CER)."""
        if not self.target_chars:
            return 0.0
        return 100.0 * self.counts[error_type] / self.target_chars

    def share(self, error_type: str) -> float:
        """Errors of one type as a % of all errors."""
        return 100.0 * self.counts[error_type] / self.errors if self.errors else 0.0

    def hand_cer(self, group: str) -> float:
        """CER of one hand group: its errors / its target characters.

        Substitutions and deletions count toward the hand of the target
        character, insertions toward the hand of the predicted character."""
        n = self.target_chars_by_hand[group]
        errors = sum(self.errors_by_hand[group].values())
        return 100.0 * errors / n if n else 0.0

    def top_confusions(self, k: int = 10) -> list[tuple[tuple[str, str], int]]:
        """Most frequent ``(target_char, predicted_char)`` substitutions."""
        return self.substitutions.most_common(k)


def summarize(pairs: Iterable[tuple[str, str]]) -> ErrorSummary:
    """Summarize ``(prediction, target)`` text pairs."""
    summary = ErrorSummary()
    for prediction, target in pairs:
        summary.target_chars += len(target)
        summary.target_chars_by_hand.update(hand_of(c) for c in target)
        summary.matches.update(matched_chars(prediction, target))
        for error_type, target_char, predicted_char in edit_ops(prediction, target):
            summary.counts[error_type] += 1
            if error_type == SUB:
                assert target_char is not None and predicted_char is not None
                summary.substitutions[(target_char, predicted_char)] += 1
                group = hand_of(target_char)
            elif error_type == DEL:
                assert target_char is not None
                summary.deletions[target_char] += 1
                group = hand_of(target_char)
            else:
                assert predicted_char is not None
                group = hand_of(predicted_char)
            summary.errors_by_hand[group][error_type] += 1
    return summary
