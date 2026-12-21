# Schedule the learning rate

In a [custom training loop](autograd.md), call `scheduler.step()` **after** the updates that use the current rate. Call it once per batch for a batch schedule or once per epoch for an epoch schedule. Construction sets the rate for interval zero. Read `optimizer.lr` for a single group or `optimizer.param_groups[i]["lr"]` for a specific group.

## Warm up and decay

The first three updates use 0.01, 0.02 and 0.03. Update four starts the cosine phase at 0.04.

```python
import boros as b
from boros import nn, optim
from boros.optim import lr_scheduler as lr

def build():
    model = nn.Linear(2, 1)
    opt = optim.AdamW(model.parameters(), lr=0.04)
    warm = lr.LinearLR(opt, start_factor=0.25, total_iters=3)
    decay = lr.CosineAnnealingLR(opt, T_max=7, eta_min=0.001)
    return model, opt, lr.SequentialLR(opt, [warm, decay], milestones=[3])

b.manual_seed(13)
model, opt, schedule = build()
x = b.tensor([[1., 0.], [0., 1.]])
y = b.tensor([[2.], [-1.]])

for _ in range(5):
    opt.zero_grad()
    loss = (model(x) - y).square().mean()
    loss.backward()
    opt.step()
    schedule.step()

print(schedule.last_epoch, schedule.get_last_lr())
```

`get_last_lr()` returns the most recent scheduled rates in [parameter group](parameter-groups.md) order. `ReduceLROnPlateau` accepts a common `min_lr` or one minimum per group. The [dense trainer](runtime.md#dense-v2) takes a rate in each `fit` call.

| Scheduler | Rate for the next interval |
|---|---|
| `StepLR(opt, step_size=3, gamma=0.5)` | Halve every third interval |
| `MultiStepLR(opt, milestones=[2, 5, 5], gamma=0.5)` | Halve at 2 and quarter at 5. A milestone of 0 applies immediately |
| `ExponentialLR(opt, gamma=0.95)` | Multiply by 0.95 each time |
| `LinearLR(opt, start_factor=0.1, end_factor=1., total_iters=5)` | Start at 10% and reach the full rate in five steps |
| `ConstantLR(opt, factor=0.1, total_iters=5)` | Start at 10% and undo the multiplier after five steps |
| `CosineAnnealingLR(opt, T_max=10, eta_min=0.001)` | Reach 0.001 after ten steps. Further steps follow the rising half of the cosine |
| `SequentialLR(opt, [warm, decay], milestones=[3])` | Start a new phase at interval 3 using the original base rate |
| `ReduceLROnPlateau(opt, patience=2)` | Reduce after three validation misses |

The first six schedulers use the current rate, so a change to a group's rate between steps affects later updates. Passing an explicit integer to `step(epoch)` computes the rate from the base instead. For `SequentialLR` use distinct, fresh instances of those six schedulers on the same optimizer. Give one positive, strictly increasing milestone per transition and step only the sequence.

## React to validation loss

For a metric schedule, call `step(metric)` once after validation. This example also uses an optimizer closure. The optimizer calls it once with gradient recording enabled and returns its result. The closure clears gradients and runs backward.

```python
net = nn.Linear(2, 1)
rule = optim.SGD(net.parameters(), lr=0.1, momentum=0.8)
plateau = lr.ReduceLROnPlateau(
    rule, mode="min", factor=0.5, patience=2, threshold=0.001,
    threshold_mode="abs", cooldown=1, min_lr=0.0001,
)
valid_x = b.tensor([[0.5, 0.5]])
valid_y = b.tensor([[0.5]])

def closure():
    rule.zero_grad()
    loss = (net(x) - y).square().mean()
    loss.backward()
    return loss

for _ in range(10):
    net.train()
    training_loss = rule.step(closure)
    with b.no_grad():
        validation_loss = (net.eval()(valid_x) - valid_y).square().mean()
    plateau.step(validation_loss)
```

With `mode="min"` and `threshold_mode="abs"` a value must be strictly below `best - threshold`. A value on that boundary counts as a miss. Use `"max"` for higher-is-better scores and `"rel"` for a threshold relative to the best value. With negative scores an absolute threshold is often clearer. Cooldown ignores misses while still recording improvements. A decrease must exceed `eps` to change the rate.

## Resume at an update boundary

Save the schedule alongside [the training snapshot](weights.md#resume-between-updates). Build the optimizer and scheduler **before** loading the snapshot so construction cannot overwrite a restored rate. The optimizer owns the live rate. The scheduler owns the base rate, interval, settings and any validation history. Keep the returned digest separately.

```python
import json

path = "update-5.safetensors"
head = b.save_checkpoint(path, model, opt, metadata={
    "schedule": json.dumps(schedule.state_dict(), allow_nan=False),
})

restored, next_opt, next_schedule = build()
meta = b.load_checkpoint(path, restored, next_opt, expect=head)
next_schedule.load_state_dict(json.loads(meta["schedule"]))
assert next_schedule.state_dict() == schedule.state_dict()
assert next_opt.lr == opt.lr
```

Use the same scheduler type and phase types when loading. The state dictionary contains Boros data and supports a strict JSON round trip. Loading validates the entire scheduler record before changing any phase. The snapshot and scheduler loads are separate operations. Restore into fresh objects if either could fail. Supply the data cursor separately when resuming a batch stream.

## Bounds and replay

Use finite, nonnegative rates up to `2**200` and integer intervals through `2**22`. Step sizes and durations must be positive. Linear and constant starting factors lie in `(0, 1]`. A linear end factor may be zero and Boros sets that endpoint exactly to zero. Plateau accepts a finite number or a single-element tensor within the Boros tensor bounds. Its reduction factor lies in `[0, 1)`.

A [graph run](autograd.md#replay-custom-training) uses one rate per group throughout `optimizer.run(losses)`. Split the work at rate changes and advance the scheduler only after a successful run. Replay checks the supplied rate and numerical updates. The schedule, metric selection and closure side effects happen in Python, outside the verified computation. Saving scheduler state enables continuation without proving the earlier decisions.

Run [the native checks](../check/schedulers.py) with `python3 -B check/schedulers.py`. With PyTorch installed, `python3 -B check/schedulers_torch.py` also compares rates, resumed updates and plateau counters [at every step](../check/schedulers_torch.py).
