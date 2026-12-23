#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Prepare one short, independent text document per call. No network or chat metadata."""
import argparse
from pathlib import Path
from ram_t1_compare import TEXT_IDS, export

DOCUMENTS = {
    'text': 'The capital of France is the city of',
    'fit-code': '''from collections import deque


def shortest_path(graph, start, end):
    """Return a shortest path in a graph with unit edge costs."""
    parent = {start: None}
    todo = deque([start])
    while todo:
        node = todo.popleft()
        if node == end:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return list(reversed(path))
        for neighbor in graph.get(node, ()):
            if neighbor not in parent:
                parent[neighbor] = node
                todo.append(neighbor)
    return []


def test_path():
    links = {1: [2, 4], 2: [3], 3: [5], 4: [5]}
    assert shortest_path(links, 1, 5) == [1, 4, 5]
    assert shortest_path(links, 5, 1) == []
    assert shortest_path(links, 4, 4) == [4]
''',
    'fit-prose': '''At the edge of a dry lake, a line of small stones marks the old shore. When the spring rains fill the valley, waves push the stones into a low ridge. As the water retreats, the ridge stays where it was. Several such lines cross the ground above the current water level. Each tells a little of the history of the lake, but a single line does not tell us how long the water stood there. To estimate its age, geologists dig a narrow trench and look for the remains of plants buried under the stones. A seed trapped in the mud may have grown in the season before the ridge formed. A root running through the ridge must be younger. The two samples together can help place a limit on the date of the flood. Nearby tree rings provide another record of wet and dry years. Comparing those rings with the layers of mud helps distinguish a single storm from a long change in climate.''',
    'test-code': '''#include <algorithm>
#include <cassert>
#include <vector>

struct Interval {
    int begin;
    int end;
};

std::vector<Interval> merge_ranges(std::vector<Interval> input) {
    std::sort(input.begin(), input.end(), [](Interval a, Interval b) {
        return a.begin < b.begin;
    });
    std::vector<Interval> out;
    for (auto item : input) {
        if (item.begin >= item.end) continue;
        if (out.empty() || item.begin > out.back().end) {
            out.push_back(item);
        } else {
            out.back().end = std::max(out.back().end, item.end);
        }
    }
    return out;
}

int main() {
    auto result = merge_ranges({{5, 8}, {1, 4}, {3, 5}, {9, 10}});
    assert(result.size() == 2);
    assert(result[0].begin == 1 && result[0].end == 8);
}
''',
    'test-prose': '''Why does a bicycle bell sound different when it is held tightly in a hand? The answer lies in how the metal moves. A small hammer strikes the rim of the bell and sets it vibrating. The round opening becomes a little wider in one direction and narrower in the other, then swings back. As the rim moves it pushes on the surrounding air. Those changes in pressure travel away as sound waves. A finger resting on the rim takes energy out of the motion each time the metal bends. The note dies away almost at once. A bell attached to its support near the center can ring much longer because that part moves very little. To hear the effect, strike the bell once with the rim free and once with a folded cloth against it. Listen for both the length of the note and the change in tone. Different patterns of vibration lose energy at different rates.''',
}

if __name__ == '__main__':
    from tokenizers import Tokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tokenizer',type=Path)
    p.add_argument('engram',type=Path)
    p.add_argument('directory',type=Path)
    p.add_argument('name',choices=DOCUMENTS)
    a = p.parse_args()
    t = Tokenizer.from_file(str(a.tokenizer))
    doc = DOCUMENTS[a.name]
    ids = t.encode(doc,add_special_tokens=False).ids
    if t.decode(ids)!=doc or (a.name=='text' and ids!=list(map(int,TEXT_IDS.split(',')))):
        p.error('tokenizer mismatch')
    ids = ids[:160]
    a.directory.mkdir(exist_ok=True)
    print('DERIVED',a.name,len(ids),'tokens')
    export(a.directory/(a.name+'.in'),a.engram,ids)
