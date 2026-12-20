"""The paper's MSE, NMSE and MAE (Eqs. 9-11), per input-label pair on the u channel, then averaged over the pairs."""
import torch


def per_pair(pred, label):
    e = pred - label
    mse = (e * e).mean((1, 2))
    return {"nmse": mse / (label * label).mean((1, 2)), "mse": mse, "mae": e.abs().mean((1, 2))}


def nmse_loss(pred, label):
    """The training loss: each pair's NMSE, averaged over the batch."""
    return per_pair(pred, label)["nmse"].mean()


@torch.no_grad()
def evaluate(predict, pairs, batch=512):
    """Mean over all pairs of each metric. `predict(u, v, mask, omega)` returns the predicted u."""
    tot, n = {"nmse": 0.0, "mse": 0.0, "mae": 0.0}, len(pairs)
    for i in range(0, n, batch):
        idx = torch.arange(i, min(i + batch, n), device=pairs.start.device)
        x, y = pairs.batch(idx)
        for k, t in per_pair(predict(*x), y).items():
            tot[k] += t.double().sum().item()
    return {k: t / n for k, t in tot.items()}
