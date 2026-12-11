"""Shortest Path Blitz — fastest exact solver.

Reads one case from the input dir (MAKEFUN_INPUT_DIR, default /input),
writes answers to the output dir (MAKEFUN_OUTPUT_DIR, default /output).
Dijkstra (exact ints) once per distinct query source, stopping as soon as
that source's targets are settled. Repeated (s, t) pairs are answered once.
Distances use generation stamps so a new source never pays an O(N) reset.
When every edge weight is tiny (max <= 8), Dial's circular-bucket Dijkstra
replaces the binary heap: O(1) queue ops instead of O(log n).
"""

import os
import sys
from heapq import heappop, heappush

DIAL_MAX_W = 8


def main():
    in_dir = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    )
    out_dir = (
        sys.argv[2]
        if len(sys.argv) > 2
        else os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    )
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()

    nums = list(map(int, data.split()))
    n = nums[0]
    m = nums[1]
    q = nums[2]

    adj = [[] for _ in range(n)]
    idx = 3
    max_w = 0
    for _ in range(m):
        u = nums[idx]
        v = nums[idx + 1]
        w = nums[idx + 2]
        idx += 3
        if w > max_w:
            max_w = w
        if u != v:  # self-loops can never improve a shortest path (w >= 0)
            adj[u].append((v, w))

    # Group queries by source; dedupe identical (s, t) pairs.
    ans = [-1] * q
    by_src = {}  # s -> {t: [query indices]}
    for qi in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
        if s == t:
            ans[qi] = 0
            continue
        d = by_src.get(s)
        if d is None:
            by_src[s] = {t: [qi]}
        else:
            lst = d.get(t)
            if lst is None:
                d[t] = [qi]
            else:
                lst.append(qi)

    if by_src:
        dist = [0] * n
        seen = [0] * n
        gen = 0
        if max_w <= DIAL_MAX_W:
            _run_dial(adj, by_src, ans, dist, seen, max_w)
        else:
            _run_heap(adj, by_src, ans, dist, seen)

    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


def _run_heap(adj, by_src, ans, dist, seen):
    push = heappush
    pop = heappop
    gen = 0
    for s, targets in by_src.items():
        gen += 1
        dist[s] = 0
        seen[s] = gen
        heap = [(0, s)]
        tpop = targets.pop
        remaining = len(targets)
        while heap:
            du, u = pop(heap)
            if du != dist[u]:
                continue
            lst = tpop(u, None)
            if lst is not None:
                for qi in lst:
                    ans[qi] = du
                remaining -= 1
                if not remaining:
                    break
            for v, w in adj[u]:
                nd = du + w
                if seen[v] != gen:
                    seen[v] = gen
                    dist[v] = nd
                    push(heap, (nd, v))
                elif nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))


def _run_dial(adj, by_src, ans, dist, seen, max_w):
    # Circular buckets of size max_w + 1: every queued distance lies within
    # (current, current + max_w], so bucket d % (max_w + 1) is unambiguous.
    nbuckets = max_w + 1
    gen = 0
    for s, targets in by_src.items():
        gen += 1
        dist[s] = 0
        seen[s] = gen
        buckets = [[] for _ in range(nbuckets)]
        buckets[0].append(s)
        pending = 1
        cur = 0
        tpop = targets.pop
        remaining = len(targets)
        while pending and remaining:
            b = buckets[cur % nbuckets]
            while b:
                u = b.pop()
                pending -= 1
                if dist[u] != cur:
                    continue
                lst = tpop(u, None)
                if lst is not None:
                    for qi in lst:
                        ans[qi] = cur
                    remaining -= 1
                    if not remaining:
                        break
                for v, w in adj[u]:
                    nd = cur + w
                    if seen[v] != gen:
                        seen[v] = gen
                        dist[v] = nd
                        buckets[nd % nbuckets].append(v)
                        pending += 1
                    elif nd < dist[v]:
                        dist[v] = nd
                        buckets[nd % nbuckets].append(v)
                        pending += 1
            if not remaining:
                break
            while pending and not buckets[cur % nbuckets]:
                cur += 1


if __name__ == "__main__":
    main()
