"""Touch-typing hand assignment for every character in the charset.

One shared definition so every experiment (in particular the channel ablation,
Exp B) splits errors by hand the same way.

Each character is assigned to the hand that presses its physical key in standard
QWERTY touch typing; shifted symbols go with their base key (``!`` is on the
``1`` key, so it is left-hand). Space, backspace, enter and shift form a separate
``other`` group.
"""

from __future__ import annotations

LEFT = "left"
RIGHT = "right"
OTHER = "other"
GROUPS = (LEFT, RIGHT, OTHER)

# Physical keys, unshifted and shifted.
_LEFT_KEYS = "`12345qwertasdfgzxcvb" + "~!@#$%QWERTASDFGZXCVB"
_RIGHT_KEYS = "67890-=yuiop[]\\hjkl;'nm,./" + "^&*()_+YUIOP{}|HJKL:\"NM<>?"
# Charset's unicode stand-ins: space, backspace (⌫), enter (⏎), shift (⇧).
_OTHER_KEYS = " ⌫⏎⇧"

HAND_OF: dict[str, str] = {
    **{c: LEFT for c in _LEFT_KEYS},
    **{c: RIGHT for c in _RIGHT_KEYS},
    **{c: OTHER for c in _OTHER_KEYS},
}


def hand_of(char: str) -> str:
    """Return ``"left"``, ``"right"`` or ``"other"`` for a charset character."""
    try:
        return HAND_OF[char]
    except KeyError:
        raise KeyError(f"No hand assigned to character {char!r}") from None
