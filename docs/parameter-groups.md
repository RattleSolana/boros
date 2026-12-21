# Train with parameter groups

Use one optimizer to give different parts of a model different rates or to exclude biases from AdamW decay. Each dictionary overrides constructor defaults for its own parameters. This example gives the bias twice the learning rate and zero weight decay.

```python
import json

import boros as b
from boros import nn, optim

def build():
    model = nn.Linear(2, 1)
    opt = optim.AdamW([
        {"params": [model.weight]},
        {"params": [model.bias], "lr": 0.02, "weight_decay": 0.0},
    ], lr=0.01, weight_decay=0.05)
    schedule = optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    return model, opt, schedule

b.manual_seed(42)
model, opt, schedule = build()
x = b.tensor([[1., 0.], [0., 1.]])
y = b.tensor([[2.], [-1.]])

for _ in range(2):
    opt.zero_grad()
    (model(x) - y).square().mean().backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    schedule.step()

assert schedule.get_last_lr() == [0.005, 0.01]
```

Read or change a live rate through `opt.param_groups[i]["lr"]`. With a single group, `opt.lr` still works. The [schedulers](schedules.md) advance all groups together and return rates in group order. For separate floors pass `min_lr=[0.001, 0.002]` to `ReduceLROnPlateau`.

## Choose the groups

Pass an ordered iterable of dictionaries to the optimizer or to `settings.bind(...)`. Each `params` entry takes one leaf tensor or an ordered iterable of leaves. Every group needs at least one parameter. Up to 4,096 leaves can participate, each appearing once. Membership and order stay fixed for the lifetime of the optimizer.

| Optimizer | Options per group | Restrictions |
|---|---|---|
| `SGD` | `lr`, `momentum` | Momentum values may differ. Either all groups use positive momentum or all use zero. |
| `Adam` | `lr`, `betas`, `eps` | Choose each beta pair when building the optimizer. |
| `AdamW` | `lr`, `betas`, `eps`, `weight_decay` | Decay applies to every active parameter in that group, including biases. Beta pairs are fixed as for Adam. |

One update uses a common buffer layout. Changing that layout or directly editing a beta pair requires a new optimizer. A missing gradient skips the parameter, including decay and its step counter. A zero gradient still participates.

## Resume training

Build the same model, groups and scheduler before loading. Keep the returned digest separately. The [checkpoint](weights.md#resume-between-updates) binds each optimizer position to a model parameter name and preserves group boundaries. Loading checks both, even when two tensors have the same shape. The saved group settings replace the constructor defaults. Adam bias corrections resume from the saved beta pairs and per-leaf step counts.

```python
path = "two-groups.safetensors"
head = b.save_checkpoint(path, model, opt, metadata={
    "schedule": json.dumps(schedule.state_dict(), allow_nan=False),
})

restored, next_opt, next_schedule = build()
meta = b.load_checkpoint(path, restored, next_opt, expect=head)
next_schedule.load_state_dict(json.loads(meta["schedule"]))
assert [g["lr"] for g in next_opt.param_groups] == [0.005, 0.01]
```

The scheduler loads separately. Use fresh objects when either load could fail. Single-group checkpoints keep the `BOROS-GRAPH-1` format. Multiple groups use `BOROS-GRAPH-2` and need a reader that supports groups.

For in-memory copies, `opt.state_dict()` uses **positional IDs** in group order. `load_state_dict` checks IDs, group sizes, settings and slot shapes. It has no model names to distinguish a fresh optimizer built with equal-shaped parameters swapped. Recreate the same order or use a named checkpoint.

## Replay an update

```python
run = opt.run((model(x) - y).square().mean(), max_grad_norm=1.0)
next_opt.run((restored(x) - y).square().mean(), max_grad_norm=1.0, verify=run)
```

A [graph run](autograd.md#replay-custom-training) uses a single global L2 clipping limit across all active groups. For matching eager clipping, pass the participating parameters in group order. Each loss in the run must use the same differentiable leaves, all owned by the optimizer. Split runs when settings or participants change. Replay checks each active leaf's numerical coefficients and updates. Group labels, inactive settings and Python scheduling decisions stay outside the record.

Run [the group tests](../check/param_groups.py) with `python3 -B check/param_groups.py`. With PyTorch installed, [the comparison](../check/param_groups_torch.py) checks clipped updates, schedules, skipped leaves and continuation.
