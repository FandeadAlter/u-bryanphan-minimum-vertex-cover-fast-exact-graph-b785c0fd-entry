# Minimum vertex cover = N - alpha(G). Exact bitmask solver:
# reductions (isolated/leaf/degree-2 fold), components, bipartite
# components via matching (Konig), other cores via maximum clique
# on the complement with a greedy coloring bound (Tomita style).
import os


def matching_alpha(adj, left, right):
    total = (left | right).bit_count()
    if left.bit_count() > right.bit_count():
        left, right = right, left
    mate = {}
    seen = [0]

    def augment(v):
        cand = adj[v] & right & ~seen[0]
        while cand:
            bit = cand & -cand
            seen[0] |= bit
            u = bit.bit_length() - 1
            if u not in mate or augment(mate[u]):
                mate[u] = v
                return True
            cand &= ~seen[0]
        return False

    matched = 0
    scan = left
    while scan:
        bit = scan & -scan
        scan ^= bit
        seen[0] = 0
        if augment(bit.bit_length() - 1):
            matched += 1
    return total - matched


def clique_size(comp, verts):
    # comp: complement adjacency rows indexed by position in verts.
    n = len(verts)
    best = [0]
    # greedy clique lower bound, several starts
    order = sorted(range(n), key=lambda i: -comp[i].bit_count())
    for s in order[:12]:
        size, cand = 1, comp[s]
        while cand:
            v = (cand & -cand).bit_length() - 1
            size += 1
            cand &= comp[v]
        if size > best[0]:
            best[0] = size

    def color_sort(cand):
        # greedy coloring of complement; returns (verts, bounds)
        verts_out, bounds = [], []
        color = 0
        rest = cand
        while rest:
            color += 1
            avail = rest
            while avail:
                bit = avail & -avail
                v = bit.bit_length() - 1
                rest ^= bit
                avail &= ~bit & ~comp[v]
                verts_out.append(v)
                bounds.append(color)
        return verts_out, bounds

    def expand(cand, size):
        verts_out, bounds = color_sort(cand)
        for i in range(len(verts_out) - 1, -1, -1):
            if size + bounds[i] <= best[0]:
                return
            v = verts_out[i]
            new = cand & comp[v]
            if new:
                expand(new, size + 1)
            elif size + 1 > best[0]:
                best[0] = size + 1
            cand ^= 1 << v

    expand((1 << n) - 1, 0)
    return best[0]


def alpha(adj, mask):
    gain = 0
    # reductions
    while True:
        target = None
        scan = mask
        while scan:
            bit = scan & -scan
            scan ^= bit
            v = bit.bit_length() - 1
            if (adj[v] & mask).bit_count() <= 2:
                target = (v, bit)
                break
        if target is None:
            break
        v, bit = target
        nb = adj[v] & mask
        gain += 1
        if nb.bit_count() < 2:
            mask &= ~(bit | nb)
        else:
            a = nb & -nb
            b = nb ^ a
            u, w = a.bit_length() - 1, b.bit_length() - 1
            if adj[u] & b:
                mask &= ~(bit | nb)
            else:
                mask &= ~nb
                merged = (adj[u] | adj[w]) & mask & ~bit
                adj[v] = merged
                upd = merged
                while upd:
                    ob = upd & -upd
                    upd ^= ob
                    adj[ob.bit_length() - 1] |= bit
    if not mask:
        return gain
    result = gain
    rest = mask
    while rest:
        seed = rest & -rest
        rest ^= seed
        left, right, pending = seed, 0, seed
        bipartite = True
        while pending:
            bit = pending & -pending
            pending ^= bit
            nb = adj[bit.bit_length() - 1] & mask
            fresh = nb & rest
            if bit & left:
                if nb & left:
                    bipartite = False
                right |= fresh
            else:
                if nb & right:
                    bipartite = False
                left |= fresh
            rest ^= fresh
            pending |= fresh
        comp_mask = left | right
        if bipartite:
            result += matching_alpha(adj, left, right)
        else:
            verts = []
            scan = comp_mask
            while scan:
                bit = scan & -scan
                scan ^= bit
                verts.append(bit.bit_length() - 1)
            pos = {v: i for i, v in enumerate(verts)}
            rows = []
            for v in verts:
                row = comp_mask & ~(adj[v] | (1 << v))
                crow = 0
                while row:
                    bit = row & -row
                    row ^= bit
                    crow |= 1 << pos[bit.bit_length() - 1]
                rows.append(crow)
            result += clique_size(rows, verts)
    return result


def main():
    name = os.listdir('/input')[0]
    with open('/input/' + name, 'rb') as f:
        nums = iter(map(int, f.read().split()))
    out = []
    for _ in range(next(nums)):
        n, m = next(nums), next(nums)
        adj = [0] * n
        for _ in range(m):
            u, v = next(nums), next(nums)
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(n - alpha(adj, (1 << n) - 1)) if n else '0')
    with open('/output/' + name[:-3] + '.out', 'w') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
