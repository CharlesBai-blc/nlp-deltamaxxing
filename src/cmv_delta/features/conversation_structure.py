"""Conversation structure features."""

import pandas as pd
from convokit import Corpus


def _token_count(text) -> int:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return len(text.split())


def _char_count(text) -> int:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return len(text)


def build_conversation_structure_df(corpus: Corpus) -> pd.DataFrame:
    """
    Compute conversation-structure features for each utterance.

    Returns DataFrame with: utt_id, conversation_id, conv_depth, position_in_conversation,
    is_root, is_reply_to_root, parent_id, parent_n_tokens, parent_n_chars,
    delta_tokens_child_minus_parent, delta_chars_child_minus_parent
    """
    # Build lookup maps
    reply_to = {}
    conv_id = {}
    text_map = {}

    for utt in corpus.iter_utterances():
        reply_to[utt.id] = utt.reply_to
        conv_id[utt.id] = utt.conversation_id
        text_map[utt.id] = utt.text if isinstance(utt.text, str) else str(utt.text)

    # Compute depths with memoization
    depth_cache = {}

    def get_depth(uid):
        if uid in depth_cache:
            return depth_cache[uid]
        depth = 0
        current = uid
        while (parent := reply_to.get(current)) and parent in reply_to:
            depth += 1
            current = parent
        depth_cache[uid] = depth
        return depth

    # Build rows
    conv_pos = {}
    rows = []

    for utt in corpus.iter_utterances():
        uid = utt.id
        parent = reply_to.get(uid)
        pos = conv_pos.get(conv_id[uid], 0)
        conv_pos[conv_id[uid]] = pos + 1

        parent_text = text_map.get(parent, "") if parent else ""
        child_text = text_map[uid]

        rows.append(
            {
                "utt_id": uid,
                "conversation_id": conv_id[uid],
                "conv_depth": get_depth(uid),
                "position_in_conversation": pos,
                "is_root": parent is None,
                "is_reply_to_root": parent is not None and reply_to.get(parent) is None,
                "parent_id": parent,
                "parent_n_tokens": _token_count(parent_text),
                "parent_n_chars": _char_count(parent_text),
                "delta_tokens_child_minus_parent": _token_count(child_text)
                - _token_count(parent_text),
                "delta_chars_child_minus_parent": _char_count(child_text)
                - _char_count(parent_text),
            }
        )

    return pd.DataFrame(rows)
