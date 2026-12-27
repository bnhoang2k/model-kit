"""The root step of a union-find: which group an item is in, for items joined two at a time.

`parent` maps each item to another of its group, and a root to itself. A caller joins two groups by
`parent[root_of(parent, a)] = root_of(parent, b)`. Which of the two roots stays is the caller's own
choice, because it can set the order the groups come out in.
"""


def root_of(parent, i):
    """The root of item `i`. Each item passed on the way is hung one step nearer to the root, so the
    next walk is shorter."""
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i
