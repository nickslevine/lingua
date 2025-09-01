# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Custom tokenizer for using a specific TikToken configuration.
"""

import tiktoken
from tiktoken.load import load_tiktoken_bpe
from typing import List, Optional, Tuple
import logging
from lingua.tokenizer import Tokenizer

logger = logging.getLogger(__name__)


class CustomTikTokenTokenizer(Tokenizer):
    """
    Custom TikToken tokenizer with specific pattern and vocabulary size.
    Matches the configuration from your load_tokenizer function.
    """
    
    def __init__(self, vocab_path: str, n_vocab: int = 65536) -> None:
        # Your exact pattern string
        pat_str = "|".join(
            [
                r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
                r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
                r"""\p{N}{1,3}""",
                r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
                r"""\s*[\r\n]+""",
                r"""\s+(?!\S)""",
                r"""\s+""",
            ]
        )
        
        # Load and filter mergeable ranks
        mergeable_ranks = load_tiktoken_bpe(vocab_path)
        mergeable_ranks = {k: v for k, v in mergeable_ranks.items() if v < n_vocab - 1}
        
        # Create the tokenizer with your exact configuration
        self.tkt_model = tiktoken.Encoding(
            name="fw",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens={
                "<|endoftext|>": n_vocab - 1,
            },
        )
        
        # Set token IDs for lingua compatibility
        self.eos_id = n_vocab - 1  # <|endoftext|>
        self.bos_id = n_vocab - 1  # Using same as EOS since no separate BOS defined
        self.n_words = n_vocab
        
        logger.info(
            f"Loaded custom tokenizer - #words: {self.n_words} - BOS/EOS ID: {self.eos_id}"
        )
    
    def encode(self, s: str, add_bos: bool, add_eos: bool):
        assert isinstance(s, str)
        
        # TikToken encode
        tokens = self.tkt_model.encode(s)
        
        # Add BOS/EOS if requested
        if add_bos:
            tokens = [self.bos_id] + tokens
        if add_eos:
            tokens = tokens + [self.eos_id]
            
        return tokens
    
    def decode(self, tokens: List[int]):
        return self.tkt_model.decode(tokens)
    
    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        if tokens is not None:
            token_bytes = self.tkt_model.decode_tokens_bytes(tokens)
        else:
            token_bytes = self.tkt_model.decode_tokens_bytes(
                self.tkt_model.encode(text, allowed_special="all")
            )
        
        text_len, offsets = 0, []
        for token in token_bytes:
            offsets.append(max(0, text_len - (0x80 <= token[0] < 0xC0)))
            text_len += sum(1 for c in token if not 0x80 <= c < 0xC0)
        substrs = [text[s:e] for s, e in zip(offsets, offsets[1:] + [None])]
        return substrs, offsets
