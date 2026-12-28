from collections import deque
import numpy as np
import hashlib

def neighbors(v, size):
    r, c = divmod(v, size)
    return [rr*size+cc for rr, cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1))
            if 0 <= rr < size and 0 <= cc < size]


def tree_maze(size, rng, algorithm="dfs"):
    n = size*size
    a = np.eye(n, dtype=bool)
    if algorithm == "dfs":
        stack = [int(rng.integers(n))]
        seen = {stack[0]}
        while stack:
            choices = [w for w in neighbors(stack[-1], size) if w not in seen]
            if not choices: stack.pop(); continue
            w = int(rng.choice(choices)); v = stack[-1]
            a[v,w] = a[w,v] = True
            seen.add(w); stack.append(w)
    elif algorithm == "wilson":
        seen = {int(rng.integers(n))}
        while len(seen) < n:
            start = next(v for v in range(n) if v not in seen)
            path = [start]; indices = {start:0}
            while path[-1] not in seen:
                nxt = int(rng.choice(neighbors(path[-1], size)))
                if nxt in indices:
                    path = path[:indices[nxt]+1]
                    indices = {v:i for i,v in enumerate(path)}
                else: indices[nxt] = len(path); path.append(nxt)
            for v,w in zip(path[:-1],path[1:]):
                a[v,w] = a[w,v] = True; seen.add(v)
    else: raise ValueError("Unknown maze generator")
    return a


def topology_id(a, size):
    grid = np.arange(size*size).reshape(size,size)
    forms = []
    for mirror in (grid, np.fliplr(grid)):
        for k in range(4):
            order = np.rot90(mirror,k).ravel()
            forms.append(np.packbits(a[np.ix_(order,order)]).tobytes())
    return hashlib.sha256(min(forms)).hexdigest()


def path_label(a, start, goal):
    parents = {start:None}; queue = deque([start])
    while queue:
        v = queue.popleft()
        if v == goal: break
        for w in np.flatnonzero(a[v]):
            w = int(w)
            if w not in parents: parents[w] = v; queue.append(w)
    if goal not in parents: raise ValueError("Disconnected graph")
    y = np.zeros(len(a),np.int64); v = goal
    while v is not None: y[v] = 1; v = parents[v]
    return y
