import math


#check gradients
def grad_norm(params):
    total = 0.0
    count = 0
    for p in params:
        if p.grad is not None:
            total += float(p.grad.data.norm(2).item() ** 2)
            count += 1
    return math.sqrt(total) if count > 0 else 0.0