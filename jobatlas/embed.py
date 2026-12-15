"""Text embeddings that run on the CPU with no download.

The default model is WordLlama `l2_supercat_256` (MIT). Its 256-dimension token table and its tokenizer ship
inside the `wordllama` package from PyPI, so nothing is fetched at run time. A text's vector is the mean of its
tokens' rows, scaled to length 1. The same steps run in the browser (docs/embed.js).

`FastEmbedder` is a second implementation of the same interface with a transformer model (multilingual
MiniLM). It downloads its model from Hugging Face on first use.
"""
import os

import numpy as np


class Embedder:
    name = "base"
    dim = 0

    def embed(self, texts):
        """list of str -> float32 array (n, dim), each row of length 1"""
        raise NotImplementedError


def wordllama_files():
    # Found without importing the package: its __init__ turns on INFO logging for every library.
    import importlib.util

    base = importlib.util.find_spec("wordllama").submodule_search_locations[0]
    return (os.path.join(base, "weights", "l2_supercat_256.safetensors"),
            os.path.join(base, "tokenizers", "l2_supercat_tokenizer_config.json"))


class WordLlamaEmbedder(Embedder):
    name = "wordllama-l2-supercat-256"
    dim = 256

    def __init__(self):
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        weights, tokenizer = wordllama_files()
        self.table = load_file(weights)["embedding.weight"].astype(np.float32)
        self.tokenizer = Tokenizer.from_file(tokenizer)

    def token_ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            ids = self.token_ids(text)
            if not ids:
                continue
            v = self.table[ids].mean(axis=0)
            n = np.linalg.norm(v)
            out[i] = v / n if n else v
        return out


class FastEmbedder(Embedder):
    """Not run in the build workspace (Hugging Face was not reachable there)."""

    def __init__(self, model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model)
        self.name = model
        self.dim = 384

    def embed(self, texts):
        v = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def get(name="wordllama"):
    if name == "wordllama":
        return WordLlamaEmbedder()
    if name == "minilm":
        return FastEmbedder()
    raise ValueError(f"unknown embedder {name!r} (wordllama or minilm)")
