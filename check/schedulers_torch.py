#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check every rate, epoch, plateau counter and resumed CPU update against PyTorch."""

import json
import warnings

import torch
from graph_torch import Compare, b


def make(lib, name, options, *, rate=.043):
    p = lib.nn.Parameter(lib.tensor([.75, -.25]))
    opt = lib.optim.AdamW([p], lr=rate, weight_decay=.035)
    lr = lib.optim.lr_scheduler
    if name == "SequentialLR":
        phases = [lr.LinearLR(opt, start_factor=.125, total_iters=4),
                  lr.ConstantLR(opt, factor=.75, total_iters=2),
                  lr.CosineAnnealingLR(opt, T_max=5, eta_min=.003)]
        schedule = lr.SequentialLR(opt, phases, milestones=[4, 8])
    else:
        schedule = getattr(lr, name)(opt, **options)
    return p, opt, schedule


def resume(lib, name, options, old):
    p, opt, schedule = make(lib, name, options, rate=.2)
    with lib.no_grad():
        p.copy_(old[0])
    state = old[2].state_dict()
    if lib is b:
        state = json.loads(json.dumps(state, allow_nan=False))
    schedule.load_state_dict(state)
    opt.load_state_dict(old[1].state_dict())
    return p, opt, schedule


def check_schedule(actual, expected, where):
    assert actual.last_epoch == expected.last_epoch, where
    assert actual.get_last_lr() == expected.get_last_lr(), (
        where, actual.get_last_lr(), expected.get_last_lr())
    if isinstance(actual, b.optim.lr_scheduler.SequentialLR):
        for i, (a, e) in enumerate(zip(actual._schedulers, expected._schedulers, strict=True)):
            check_schedule(a, e, (where, i))
    elif isinstance(actual, b.optim.lr_scheduler.ReduceLROnPlateau):
        for field in ("best", "num_bad_epochs", "cooldown_counter", "in_cooldown", "min_lrs"):
            assert getattr(actual, field) == getattr(expected, field), (where, field)
    else:
        assert actual.base_lrs == expected.base_lrs, where
        if actual.last_epoch >= 0:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="To get the last learning rate.*")
                assert actual.get_lr() == expected.get_lr(), where


def update(lib, state, target):
    p, opt, _ = state

    def closure():
        assert lib.is_grad_enabled()
        opt.zero_grad()
        objective = (p - target).square().sum()
        objective.backward()
        return objective

    with lib.no_grad():
        return opt.step(closure)


def trajectory(compare, name, options):
    actual, expected = make(b, name, options), make(torch, name, options)
    # Include ties at and inside both relative and absolute improvement boundaries.
    metrics = [2., 2., 1.75, 2.25, 2., 2., 1., 1., .875, 1.125, 1., 1., -.5, -.5,
               -.75, .5, .5, .5, .5, .5, .5, .5]
    for step, metric in enumerate(metrics):
        where = (name, options, step)
        if step in (3, 4, 9, 13):
            actual = resume(b, name, options, actual)
            expected = resume(torch, name, options, expected)
        check_schedule(actual[2], expected[2], where)
        if step in (2, 11):
            # Chainable schedules must respect a manual rate change.
            actual[1].lr *= .8
            expected[1].param_groups[0]["lr"] *= .8
        assert actual[1].lr == expected[1].param_groups[0]["lr"], where
        target = (step % 5 - 2) / 7
        compare(update(b, actual, target), update(torch, expected, target), (where, "loss"))
        compare(actual[0], expected[0], (where, "weight"))
        slots = actual[1].state[actual[0]]
        for key in ("exp_avg", "exp_avg_sq"):
            compare(slots[key], expected[1].state[expected[0]][key], (where, key))
        if name == "ReduceLROnPlateau":
            actual[2].step(b.tensor(metric))
            expected[2].step(torch.tensor(metric))
        elif step in (15, 18) and name != "SequentialLR":
            epoch = 1 if step == 15 else 9
            actual[2].step(epoch)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The epoch parameter.*")
                expected[2].step(epoch)
        else:
            actual[2].step()
            expected[2].step()
        assert actual[1].lr == expected[1].param_groups[0]["lr"], where
        check_schedule(actual[2], expected[2], where)
    return len(metrics)


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    cases = [
        ("StepLR", dict(step_size=3, gamma=.7)),
        ("MultiStepLR", dict(milestones=[0, 1, 3, 3, 7, 10], gamma=.45)),
        ("ExponentialLR", dict(gamma=.85)),
        ("LinearLR", dict(start_factor=.12, end_factor=.95, total_iters=5)),
        ("LinearLR", dict(start_factor=1., end_factor=0., total_iters=4)),
        ("ConstantLR", dict(factor=.3, total_iters=3)),
        ("CosineAnnealingLR", dict(T_max=1)),
        ("CosineAnnealingLR", dict(T_max=4, eta_min=.002)),
        ("SequentialLR", {}),
    ]
    for mode in ("min", "max"):
        for threshold_mode in ("rel", "abs"):
            cases.append(("ReduceLROnPlateau", dict(mode=mode, threshold_mode=threshold_mode,
                          threshold=.125, patience=1, cooldown=2, min_lr=[.004], factor=.5)))
    cases.append(("ReduceLROnPlateau", dict(patience=0, cooldown=0, eps=.002, factor=.4)))
    compare = Compare()
    steps = sum(trajectory(compare, name, options) for name, options in cases)
    print(f"PyTorch {torch.__version__}, {len(cases)} schedules, {steps} matching rates, "
          f"{compare.values} loss, weight and moment values, max absolute error {compare.peak:.6g}")


if __name__ == "__main__":
    main()
