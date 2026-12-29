"""Batch a zero-risk fanout scan without changing its logical transcript."""
from .fanout import parameters


def scan(weights, tau, batch_size, evaluate):
    """evaluate(block) may permute execution and must return {key: bit}."""
    w, _, t, g = parameters(weights, 0, tau)
    if not w or type(batch_size) is not int or batch_size < 1:
        raise ValueError("require a nonempty table and positive batch size")
    order = sorted(range(len(w)), key=lambda j: -w[j])
    deficit = t*sum(w)
    answer = [False]*len(w)
    start = 0
    while start < len(w):
        optimistic = deficit
        end = start
        while optimistic > 0:
            optimistic -= (t+g)*w[order[end]]
            end += 1
        end = min(len(w), ((end+batch_size-1)//batch_size)*batch_size)
        block = order[start:end]
        labels = evaluate(block)
        if labels.keys() != set(block):
            raise ValueError("incomplete or extraneous inference")
        for pos in range(start,end):
            j = order[pos]
            answer[j] = bool(labels[j])
            deficit -= (t+g*answer[j])*w[j]
            if deficit <= 0:
                return answer, pos+1, end
        start = end
    raise RuntimeError("a census must suffice")


def batches(block, lengths, size, packed):
    """Preserve a partial batch. Sort only the compulsory full batches."""
    if size < 1:
        raise ValueError("invalid batch size")
    stop = len(block)//size*size
    ids = sorted(block[:stop],key=lengths.__getitem__) if packed else block[:stop]
    for i in range(0,stop,size):
        yield ids[i:i+size]
    if stop < len(block):
        yield block[stop:]
