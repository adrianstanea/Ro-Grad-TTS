"""A7 (a) (docs/collab/contract/A7-batch-brief.md §1): Grad-TTS's blank id and vocabulary are named once, and every
id of the shared ro_tts_frontend table must stay below the blank. Gates-first: red at the pre-change commit."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_blank_and_vocab_named_once():
    from gradtts_ro.vocab import BLANK_ID, N_VOCAB

    assert (BLANK_ID, N_VOCAB) == (179, 180)


def test_shared_ids_below_blank():
    from ro_tts_frontend.symbols import symbol_to_id

    from gradtts_ro.vocab import BLANK_ID

    assert max(symbol_to_id.values()) < BLANK_ID


def test_a_new_shared_symbol_at_the_blank_is_refused():  # the mutant of the brief: one more symbol in the table
    from ro_tts_frontend.symbols import symbol_to_id

    from gradtts_ro.text_processing.symbols import symbols
    from gradtts_ro.vocab import BLANK_ID, check_blank

    grown = list(symbol_to_id.values()) + [BLANK_ID]
    with pytest.raises(RuntimeError, match="blank"):
        check_blank(grown, len(symbols))
    with pytest.raises(RuntimeError, match="legacy"):
        check_blank(symbol_to_id.values(), len(symbols) + 1)


@pytest.mark.parametrize("rel", ["data.py", "gradtts_ro/adapter.py", "gradtts_ro/backend.py"])
def test_every_path_uses_the_named_blank(rel):
    src = (ROOT / rel).read_text(encoding="utf-8")
    assert not re.search(r"len\(symbols\)", src), f"{rel} still derives the blank from len(symbols)"
    assert "from gradtts_ro.vocab import" in src
