"""
This modules defines the interface for tokenizers.
A tokenizer is an object that can convert a string into a list of token ids
and vice versa. It can also be optionally trained on a corpus to learn
a vocabulary.
"""

from abc import ABC, abstractmethod


class Tokenizer(ABC):
    """
    Abstract base class for tokenizers.
    """
    def train(self, corpus: str) -> None:
        """
        Fit the tokenizer on the corpus. The tokenizer will then be able 
        to tokenize any text as long as it contains the characters also 
        present in the corpus.
        A large corpus from target training set is preferred as it results 
        in more efficient token representation.
        """

    @abstractmethod
    def encode(self, string: str) -> list[int]:
        """
        Convert a string into a list of token ids.
        """

    @abstractmethod
    def decode(self, tokens: list[int]) -> str:
        """
        Convert a list of token ids back into a string.
        """
