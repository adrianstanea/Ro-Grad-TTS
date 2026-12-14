"""Grad-TTS token vocabulary, named once (A7 (a), docs/collab/contract/A7-batch-brief.md §1).

The blank token inserted by ``add_blank`` has id ``BLANK_ID`` = 179: the length of the legacy keithito table
(``gradtts_ro.text_processing.symbols``), which is what every Grad-TTS checkpoint was trained with. It is not the shared
``ro_tts_frontend`` table's length: the engine path encodes with the shared table, whose ids must all stay below the
blank, so this module refuses to import if the shared table ever grows into it (or the legacy table changes length).
"""
from ro_tts_frontend.symbols import symbol_to_id as _shared_symbol_to_id

from gradtts_ro.text_processing.symbols import symbols as _legacy_symbols

BLANK_ID = 179
N_VOCAB = BLANK_ID + 1  # the embedding size: the legacy table plus the blank


def check_blank(shared_ids, legacy_len, blank_id=BLANK_ID):
    """Raise ``RuntimeError`` unless the legacy table has ``blank_id`` symbols and every shared id is below it."""
    if legacy_len != blank_id:
        raise RuntimeError(f"the legacy symbol table has {legacy_len} symbols; Grad-TTS's blank id {blank_id} assumes "
                           f"{blank_id} (every checkpoint's vocabulary depends on it)")
    clash = sorted({i for i in shared_ids if i >= blank_id})
    if clash:
        raise RuntimeError(f"shared ro_tts_frontend ids {clash} reach Grad-TTS's blank id {blank_id}: a new symbol "
                           "would be read as the blank (A7 (a); handle it under THESIS's (a) rule before training)")


check_blank(_shared_symbol_to_id.values(), len(_legacy_symbols))
