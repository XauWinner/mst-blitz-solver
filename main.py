"""Exact minimum spanning tree weight, built for speed in pure Python.

Reads the single graph file in /input and writes the answer to /output.
The graph is undirected with 0-based vertices; loops and repeated edges
may occur and equal weights are common.  Weights are exact integers below
2**62 and the answer may exceed 2**63, so every weight and the running
total stay Python ints end to end -- never floats, never fixed width.

Algorithm: Kruskal.  Edges are visited in nondecreasing weight order via
an index sort (``sorted(range(m), key=weights.__getitem__)``), which
benchmarked faster than sorting (weight, u, v) tuples or packed integers:
no tuple is built per edge and equal weights never pay for tie-breaking
comparisons on the endpoints.  Union-find is iterative with path halving
and union by size, inlined in the scan loop with a fast path for vertices
that are already roots, and the scan stops as soon as n - 1 edges are
taken.  A graph that never connects yields -1.
"""

import heapq
import os


def kruskal(order, us, vs, ws, n, convert_weights):
    """Total weight of the MST, or -1 when the graph is disconnected.

    ``order`` lists edge indices by nondecreasing weight; ``us``, ``vs``
    and ``ws`` are the parallel endpoint and weight columns.  When
    ``convert_weights`` is true the weight column still holds decimal
    byte tokens and only the weights of taken edges are converted to
    int, which is the whole point of that representation.
    """
    parent = list(range(n))
    size = [1] * n
    total = 0
    taken = 0
    need = n - 1
    for i in order:
        u = us[i]
        v = vs[i]
        if u == v:
            continue  # a loop can never join two components
        root_u = parent[u]
        if root_u != u:
            while parent[root_u] != root_u:
                parent[root_u] = parent[parent[root_u]]
                root_u = parent[root_u]
            parent[u] = root_u
        root_v = parent[v]
        if root_v != v:
            while parent[root_v] != root_v:
                parent[root_v] = parent[parent[root_v]]
                root_v = parent[root_v]
            parent[v] = root_v
        if root_u != root_v:
            if size[root_u] < size[root_v]:
                root_u, root_v = root_v, root_u
            parent[root_v] = root_u
            size[root_u] += size[root_v]
            total += int(ws[i]) if convert_weights else ws[i]
            taken += 1
            if taken == need:
                return total
    return -1


def solve_int(data):
    """Parse every number as an int (C loops) and run Kruskal.

    ``data.split()`` plus ``map(int, ...)`` tokenises and converts in C;
    strided slices then split the flat list into the u, v and w columns
    without a Python-level loop over the edges.
    """
    nums = list(map(int, data.split()))
    n = nums[0]
    m = nums[1]
    us = nums[2::3]
    vs = nums[3::3]
    ws = nums[4::3]
    order = sorted(range(m), key=ws.__getitem__)
    return kruskal(order, us, vs, ws, n, False)


def scan_tokens(order, us, vs, ws, n):
    """Kruskal scan over byte-token endpoints and weights.

    Endpoints stay decimal byte tokens until an edge is actually
    scanned, so only scanned edges pay ``int()`` conversion; a loop is
    recognised by token equality, which is exact because the input
    spec writes endpoints with no leading zeros.  Taken weights are
    converted the same way.  Returns the MST weight, or -1 when the
    scanned edges do not connect the graph.
    """
    parent = list(range(n))
    size = [1] * n
    total = 0
    taken = 0
    need = n - 1
    for i in order:
        ut = us[i]
        vt = vs[i]
        if ut == vt:
            continue  # a loop can never join two components
        u = int(ut)
        v = int(vt)
        root_u = parent[u]
        if root_u != u:
            while parent[root_u] != root_u:
                parent[root_u] = parent[parent[root_u]]
                root_u = parent[root_u]
            parent[u] = root_u
        root_v = parent[v]
        if root_v != v:
            while parent[root_v] != root_v:
                parent[root_v] = parent[parent[root_v]]
                root_v = parent[root_v]
            parent[v] = root_v
        if root_u != root_v:
            if size[root_u] < size[root_v]:
                root_u, root_v = root_v, root_u
            parent[root_v] = root_u
            size[root_u] += size[root_v]
            total += int(ws[i])
            taken += 1
            if taken == need:
                return total
    return -1


def solve_bytes(data, n, m):
    """Kruskal without converting every weight to an int first.

    For a dense graph with long weight tokens, converting tens of
    thousands of 19-digit weights dominates the run while at most n - 1
    of them can enter the tree.  Weights are plain decimal with no sign,
    so zero-padding each token to 19 bytes (2**62 has 19 digits) makes
    lexicographic byte order exactly numeric order; the scan then
    converts only the weights it actually takes.

    When n is small the tree needs only n - 1 edges, so a partial
    selection of the lightest edges (``heapq.nsmallest``) plus deferred
    endpoint conversion avoids sorting and converting the whole edge
    list; if that prefix does not connect the graph, the scan restarts
    over the full sorted order, so correctness never depends on the
    prefix being large enough.
    """
    toks = data.split()
    ws = toks[4::3]
    keys = [w.zfill(19) for w in ws]
    if n <= 2000:
        us = toks[2::3]
        vs = toks[3::3]
        k = min(m, max(2048, 6 * n))
        order = heapq.nsmallest(k, range(m), key=keys.__getitem__)
        result = scan_tokens(order, us, vs, ws, n)
        if result != -1 or k == m:
            return result
        order = sorted(range(m), key=keys.__getitem__)
        return scan_tokens(order, us, vs, ws, n)
    us = list(map(int, toks[2::3]))
    vs = list(map(int, toks[3::3]))
    order = sorted(range(m), key=keys.__getitem__)
    return kruskal(order, us, vs, ws, n, True)


def solve(data):
    """Answer for one input file's bytes: MST weight, 0, or -1.

    Only the header is parsed up front, to take the trivial exits and to
    pick the representation: the byte-token path only pays when the
    graph is dense (few vertices, so few weight conversions) and the
    average edge line is long (so the weights are long tokens).  Every
    other shape goes through the all-int path.
    """
    head = data[:data.find(b"\n")].split()
    n = int(head[0])
    m = int(head[1])
    if n == 1:
        return 0  # one vertex is already spanned, loops or not
    if m < n - 1:
        return -1  # too few edges to connect n vertices
    if n * 8 < m and len(data) > 22 * m:
        return solve_bytes(data, n, m)
    return solve_int(data)


def main():
    """Read the only file in /input, write its answer into /output.

    Standard input and output are not used in grading.  The output name
    mirrors the input name with the ``.in`` suffix replaced by ``.out``.
    """
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        answer = solve(handle.read())
    with open("/output/" + name[:-2] + "out", "w") as handle:
        handle.write(str(answer) + "\n")


if __name__ == "__main__":
    main()
