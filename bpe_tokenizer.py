"""
A Byte Pair Encoding (BPE) tokenizer immplementation of the Tokenizer interface.
"""

import pickle
from collections import Counter

from tqdm import tqdm

from tokenizer import Tokenizer


class BPETokenizer(Tokenizer):
    """
    A Byte Pair Encoding (BPE) tokenizer implementation of the Tokenizer interface.

    Abstraction Function(vocab, merges, max_vocabulary_size):
        Represents a tokenizer that can generate indices for strings
        by converting to raw bytes and repeatedly merging using the merges
        dictionary until no more merges can be applied. The tokenizer can
        also decode a list of indices back into a string using the vocab
        mapping the indices to byte sequences.

    Representation Invariant:
        - Merges must only contain pairs of indices that exist in the vocab
        and must only map to indices that are greater than
        255 (the initial byte values) and are in the vocab.

        - Vocab must always contain the initial 256 byte values mapped to
        their corresponding byte sequences to ensure that any string can be
        tokenized.
    """

    def __init__(self):
        # used for decoding
        # vocab maps an integer token back to a byte sequence.
        # E.g. if 2456 represents 'salam' it will be mapped to the corresponding bytes
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # for encoding/tokenizing
        self.merges: dict[tuple[int, int], int] = (
            {}
        )  # keeps a track of which merges to play

    def train(self, corpus: str, max_vocabulary_size=1_000):
        # Size of corpus = N
        # Vocabulary size = M
        indices = list(
            corpus.encode("utf-8")
        )  # this converts it all into bytes so need to do an initial pass. Start merging!

        assert (
            max_vocabulary_size >= 256
        ), "Vocab is too small. Must atleast have an entry for each ascii character"

        print("Training BPE tokenizer...")
        iterations = max_vocabulary_size - len(self.vocab)
        for _ in tqdm(range(iterations)):
            pair_count: Counter[tuple[int, int]] = Counter(
                zip(indices[:-1], indices[1:])
            )
            if not pair_count: # string is empty
                break

            most_common_pair, freq = pair_count.most_common(1)[0]

            if freq == 1:
                break

            assigned_idx = len(self.vocab)  # assign the next avaialble idx
            self.merges[most_common_pair] = assigned_idx

            idx_1, idx_2 = most_common_pair
            self.vocab[assigned_idx] = self.vocab[idx_1] + self.vocab[idx_2]

            # Welp, this is expensive
            new_indices = []
            i = 0
            while i < len(indices):  # O(N)
                if (
                    i < len(indices) - 1
                    and (indices[i], indices[i + 1]) == most_common_pair
                ):
                    new_indices.append(assigned_idx)
                    i += 1
                else:
                    new_indices.append(indices[i])
                i += 1

            indices = new_indices

        print(f"Generated vocabulary size = {len(self.vocab)}")
        return indices

    def encode(self, string: str) -> list[int]:
        # This implentation is incorrect. It does not apply merge in the correct order. It should
        # apply merges in the order they were created during training, not just any applicable
        # merge.

        # A correct and better implementation would be to build a heap of indices such that
        # the pairs with the earliest merges are at the top and in those, the pairs that appear first.
        # This would take nlog(n) time to build the heap and then log(n) time to pop each element
        # and replace it in the indices list. A linked list would be a better data structure but would
        # require O(N) access time which defeats the purpose?

        indices = list(string.encode("utf-8"))
        # i = 0
        # while i < len(indices) - 1:
        #     pair = (indices[i], indices[i + 1])
        #     if pair in self.merges:
        #         indices[i] = self.merges[pair]
        #         indices.pop(i + 1)
        #         if i > 0:
        #             i -= 1  # re-check the new token with its left neighbor
        #     else:
        #         i += 1

        for merge in tqdm(self.merges, desc="Encoding string"):
            i = 0
            new_indices = []
            merge_result = self.merges[merge]
            while i < len(indices):
                if i < len(indices) - 1 and (indices[i], indices[i + 1]) == merge:
                    new_indices.append(merge_result)
                    i += 2
                else:
                    new_indices.append(indices[i])
                    i += 1
            indices = new_indices
        return indices

    def decode(self, tokens: list[int]) -> str:
        raw_bytes = bytes()
        for idx in tokens:
            raw_bytes += self.vocab[idx]
        return raw_bytes.decode("utf-8")

    def save(self, path: str) -> None:
        """
        Save the tokenizer's vocab and merges to a file.
        """
        with open(path, "wb") as f:
            pickle.dump((self.vocab, self.merges), f)

    def load(self, path: str) -> None:
        """
        Load the tokenizer's vocab and merges from a file.
        """
        with open(path, "rb") as f:
            self.vocab, self.merges = pickle.load(f)


def main(args=None):
    """
    Example usage of the BPETokenizer.
    """

    test_str = (
        "My name is Osman Siddique. I am a computer science student at the "
        "University of Illinois at Urbana-Champaign. I love programming and learning "
        "new things. I am currently learning about natural language processing and machine "
        "learning. I hope to one day work in the field of artificial intelligence and make a "
        "positive impact on the world."
    )


    t = BPETokenizer()
    if args and args.save_file:
        t.load(args.save_file)
    else:
        with open("./data/corpora/gutenberg/austen-emma.txt", encoding="utf-8") as f:
            corpus = f.read()
        t.train(corpus)

    t.save("./temp/bpe_tokenizer.pkl")

    tokens = t.encode(test_str)

    print(tokens)
    print(t.decode(tokens))


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--save-file', type=str, help='Path to the saved the tokenizer', required=False)
    
    args = parser.parse_args()

    main(args)
