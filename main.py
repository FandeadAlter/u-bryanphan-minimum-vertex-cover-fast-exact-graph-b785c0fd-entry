# Exact minimum vertex cover: N - alpha(G), bitmask branch and bound.
import os


def bipartite_alpha(adj, left, right):
    """Maximum independent set size in a bipartite component."""
    count = (left | right).bit_count()
    if left.bit_count() > right.bit_count():
        left, right = right, left

    mate = [-1] * len(adj)
    seen = 0

    def augment(v):
        nonlocal seen
        choices = adj[v] & right & ~seen
        while choices:
            bit = choices & -choices
            seen |= bit
            u = bit.bit_length() - 1
            old = mate[u]
            if old < 0 or augment(old):
                mate[u] = v
                return True
            choices &= ~seen
        return False

    matching = 0
    while left:
        bit = left & -left
        left ^= bit
        seen = 0
        if augment(bit.bit_length() - 1):
            matching += 1
    return count - matching


def anticomponent(adj, mask):
    """One connected component of the complement induced by mask."""
    reached = pending = mask & -mask
    while pending:
        bit = pending & -pending
        pending ^= bit
        fresh = mask & ~(reached | adj[bit.bit_length() - 1])
        reached |= fresh
        pending |= fresh
    return reached


def clique_alpha(adj, mask):
    """Maximum independent set via maximum clique in the complement."""
    vertices = []
    scan = mask
    while scan:
        bit = scan & -scan
        scan ^= bit
        vertices.append(bit.bit_length() - 1)

    # Low bits have high degree in the complement.
    vertices.sort(key=lambda v: (adj[v] & mask).bit_count())
    n = len(vertices)
    full = (1 << n) - 1
    position = [0] * len(adj)
    for i, v in enumerate(vertices):
        position[v] = 1 << i

    dense = sum((adj[v] & mask).bit_count() for v in vertices) > n * (n - 1) // 2
    original = [0] * n
    complement = [0] * n
    for i, v in enumerate(vertices):
        if dense:
            scan = mask & ~(adj[v] | (1 << v))
        else:
            scan = adj[v] & mask
        row = 0
        while scan:
            bit = scan & -scan
            scan ^= bit
            row |= position[bit.bit_length() - 1]
        if dense:
            complement[i] = row
            original[i] = full ^ (1 << i) ^ row
        else:
            original[i] = row
            complement[i] = full ^ (1 << i) ^ row

    # Greedy lower bounds with opposite tie-breaking orders.
    best = 0
    for reverse in (False, True):
        remaining = full
        size = 0
        while remaining:
            scan = remaining
            minimum = n + 1
            chosen = 0
            while scan:
                if reverse:
                    v = scan.bit_length() - 1
                    bit = 1 << v
                else:
                    bit = scan & -scan
                    v = bit.bit_length() - 1
                scan ^= bit
                degree = (original[v] & remaining).bit_count()
                if degree < minimum:
                    minimum = degree
                    chosen = v
                    if degree == 0:
                        break
            remaining &= ~(original[chosen] | (1 << chosen))
            size += 1
        if size > best:
            best = size

    def expand(candidates, size):
        nonlocal best
        if size + candidates.bit_count() <= best:
            return

        # Independent color classes in the complement are cliques
        # in the original graph. Each prefix uses at most its color.
        remaining = candidates
        color = 0
        threshold = best - size
        order = []
        bounds = []
        while remaining:
            color += 1
            available = remaining
            if color <= threshold:
                # These vertices remain available to descendants,
                # but cannot themselves start an improving branch.
                while available:
                    bit = available & -available
                    remaining ^= bit
                    available &= original[bit.bit_length() - 1]
            else:
                while available:
                    bit = available & -available
                    v = bit.bit_length() - 1
                    remaining ^= bit
                    available &= original[v]
                    order.append(v)
                    bounds.append(color)

        for i in range(len(order) - 1, -1, -1):
            if size + bounds[i] <= best:
                return
            v = order[i]
            following = candidates & complement[v]
            if following:
                expand(following, size + 1)
            elif size + 1 > best:
                best = size + 1
            candidates ^= 1 << v

    expand(full, 0)
    return best


def independent(adj, mask):
    """Exact independence number; reductions may modify adj within mask."""
    gain = 0

    while mask:
        scan = mask
        while scan:
            bit = scan & -scan
            scan ^= bit
            v = bit.bit_length() - 1
            neighbors = adj[v] & mask
            degree = neighbors.bit_count()
            if degree > 2:
                continue

            gain += 1
            if degree < 2:
                # Select an isolated vertex or a leaf.
                mask &= ~(bit | neighbors)
            else:
                a = neighbors & -neighbors
                b = neighbors ^ a
                u = a.bit_length() - 1
                w = b.bit_length() - 1
                if adj[u] & b:
                    # A degree-2 simplicial vertex can be selected.
                    mask &= ~(bit | neighbors)
                else:
                    # Fold {u, v, w} into v. The new vertex represents
                    # selecting both u and w; alpha decreases by one.
                    mask &= ~neighbors
                    merged = (adj[u] | adj[w]) & mask & ~bit
                    adj[v] = merged
                    update = merged
                    while update:
                        other = update & -update
                        update ^= other
                        adj[other.bit_length() - 1] |= bit
            break
        else:
            break

    if not mask:
        return gain

    remaining = mask
    result = gain
    while remaining:
        seed = remaining & -remaining
        remaining ^= seed
        left = pending = seed
        right = 0
        bipartite = True

        # Discover an original component and attempt to two-color it.
        while pending:
            bit = pending & -pending
            pending ^= bit
            neighbors = adj[bit.bit_length() - 1] & mask
            fresh = neighbors & remaining
            if bit & left:
                if neighbors & left:
                    bipartite = False
                right |= fresh
            else:
                if neighbors & right:
                    bipartite = False
                left |= fresh
            remaining ^= fresh
            pending |= fresh

        component = left | right
        if bipartite:
            result += bipartite_alpha(adj, left, right)
            continue

        part = anticomponent(adj, component)
        if part == component:
            result += clique_alpha(adj, component)
            continue

        # Across complement components every original edge is present,
        # so an independent set belongs entirely to one component.
        largest = independent(adj, part)
        rest = component ^ part
        while rest:
            part = anticomponent(adj, rest)
            rest ^= part
            if part.bit_count() > largest:
                value = independent(adj, part)
                if value > largest:
                    largest = value
        result += largest

    return result


def main():
    filename = os.listdir('/input')[0]
    with open('/input/' + filename, 'rb') as source:
        numbers = map(int, source.read().split())

    answers = []
    for _ in range(next(numbers)):
        n = next(numbers)
        m = next(numbers)
        if m == 0:
            answers.append('0')
            continue

        # Direct labels support either 0..n-1 or 1..n. If zero never
        # occurs, choosing the latter only relocates an isolated vertex.
        adj = [0] * (n + 1)
        for _ in range(m):
            u = next(numbers)
            v = next(numbers)
            adj[u] |= 1 << v
            adj[v] |= 1 << u

        if adj[0]:
            mask = (1 << n) - 1
        else:
            mask = ((1 << n) - 1) << 1

        # Also handle self-loops: their vertices must be in the cover.
        scan = mask
        while scan:
            bit = scan & -scan
            scan ^= bit
            if adj[bit.bit_length() - 1] & bit:
                mask ^= bit

        answers.append(str(n - independent(adj, mask)))

    with open('/output/' + filename[:-3] + '.out', 'w') as destination:
        destination.write('\n'.join(answers) + '\n')


if __name__ == '__main__':
    main()
