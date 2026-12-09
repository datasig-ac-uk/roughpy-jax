"""Index tables for lifting generator maps to tensor algebras.

A generator map is a length-``in_width`` sequence ``gen_map`` where
``gen_map[j]`` is the output generator that input generator ``j`` is sent to,
or ``-1`` if ``j`` is sent to zero. Mapped entries must be distinct (the map is
injective on its domain).

Because the generator map is injective on its domain, each output word has at
most one source word. This allows the lifted map to be implemented as a gather:
``out[i] = x[src[i]]`` where ``src[i] >= 0``, and ``out[i] = 0`` otherwise.
"""

UNMAPPED = -1
