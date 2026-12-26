"""Trie for free-path word search (B2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ..types import Query


@dataclass
class TrieNode:
    children: dict[str, "TrieNode"] = field(default_factory=dict)
    terminals: list[int] = field(default_factory=list)


@dataclass
class Trie:
    root: TrieNode
    query_ids: dict[str, list[int]]


def build_trie(queries: Sequence[Query]) -> Trie:
    root = TrieNode()
    ids: dict[str, list[int]] = {}
    for query in queries:
        text = query.text
        ids.setdefault(text, []).append(query.id)
        node = root
        for ch in text:
            node = node.children.setdefault(ch, TrieNode())
        node.terminals.append(query.id)
    return Trie(root=root, query_ids=ids)
