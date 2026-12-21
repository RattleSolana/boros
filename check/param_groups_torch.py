#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare grouped eager updates and clipped GraphRuns with PyTorch on CPU."""

import json

import torch
from graph_torch import Compare, b


def build(lib, name, schedule):
    params = [lib.nn.Parameter(lib.tensor(row)) for row in
              ([.3, -.25, .75], [.8, -.7, .25], [.05, -.4, .7], [-.2, .3, .1])]
    a, c, d, e = params
    groups = [dict(params=[a, c], lr=.03), dict(params=[d], lr=.015), dict(params=[e])]
    if name == "momentum":
        for group, momentum in zip(groups, (.5, .8, .91), strict=True):
            group["momentum"] = momentum
        name = "SGD"
    if name in ("Adam", "AdamW"):
        groups[0].update(betas=(.78, .93), eps=2e-6)
        groups[1].update(betas=(.89, .98), eps=1e-9)
        groups[2].update(betas=(.78, .93), eps=1e-7)
    if name == "AdamW":
        groups[0]["weight_decay"] = .07
        groups[1]["weight_decay"] = 0.
    opt = getattr(lib.optim, name)(groups, lr=.004)
    lr = lib.optim.lr_scheduler
    kind, options = schedule
    if kind == "SequentialLR":
        phases = [lr.LinearLR(opt, start_factor=.2, total_iters=3),
                  lr.CosineAnnealingLR(opt, T_max=4, eta_min=.0005)]
        scheduler = lr.SequentialLR(opt, phases, [3])
    else:
        scheduler = getattr(lr, kind)(opt, **options)
    return params, opt, scheduler


def resumed(lib, name, schedule, previous):
    p, opt, scheduler = build(lib, name, schedule)
    with lib.no_grad():
        for current, old in zip(p, previous[0], strict=True):
            current.copy_(old)
    state = previous[2].state_dict()
    if lib is b:
        state = json.loads(json.dumps(state, allow_nan=False))
    scheduler.load_state_dict(state)
    opt.load_state_dict(previous[1].state_dict())
    return p, opt, scheduler


def loss(parameters, block):
    a, c, d, e = parameters
    output = a.square() + c if block % 3 else c
    if block % 4 != 1:
        output = output + d
    if block % 2:
        output = output * e
    return (output - .2).square().mean()


def compare_state(check, actual, expected, where):
    params, opt, scheduler = actual
    ref_params, ref, ref_schedule = expected
    assert scheduler.get_last_lr() == ref_schedule.get_last_lr(), where
    assert scheduler.last_epoch == ref_schedule.last_epoch, where
    assert [g["lr"] for g in opt.param_groups] == [g["lr"] for g in ref.param_groups], where
    state = opt.state
    for p, q in zip(params, ref_params, strict=True):
        check(p, q, where)
        for key, value in ref.state.get(q, {}).items():
            if key == "step":
                assert state[p][key] == int(value), where
            else:
                check(state[p][key], value, (where, key))


def trajectory(check, name, schedule):
    eager = build(b, name, schedule)
    closed = build(b, name, schedule)
    reference = build(torch, name, schedule)
    count = 0
    for block, steps in enumerate((2, 1, 3, 2, 1, 3, 2, 1)):
        if block in (2, 5):
            eager = resumed(b, name, schedule, eager)
            closed = resumed(b, name, schedule, closed)
            reference = resumed(torch, name, schedule, reference)
        if block == 4:
            for _, opt, _ in (eager, closed, reference):
                opt.param_groups[1]["lr"] *= .4
        limit = (None, .075, .3, 0.)[block % 4]
        fast = closed[1].run([loss(closed[0], block)] * steps, max_grad_norm=limit)
        assert fast.verify()
        for recorded in fast.losses:
            where = (name, schedule[0], block, count)
            for lib, (params, opt, _) in ((torch, reference), (b, eager)):
                opt.zero_grad()
                objective = loss(params, block)
                objective.backward()
                if limit is not None:
                    lib.nn.utils.clip_grad_norm_(params, limit, foreach=False)
                opt.step()
                if lib is b:
                    assert recorded == objective.item(), where
                else:
                    check(b.tensor(recorded), objective, (where, "loss"))
            compare_state(check, eager, reference, where)
            count += 1
        for p, q in zip(eager[0], closed[0], strict=True):
            assert p._node.read() == q._node.read(), where
            assert eager[1]._states.get(p) == closed[1]._states.get(q), where
        for _, _, scheduler in (eager, closed, reference):
            if schedule[0] == "ReduceLROnPlateau":
                scheduler.step((1., 1., .9, .9, 1., 1., 1., 1.)[block])
            else:
                scheduler.step()
        compare_state(check, closed, reference, where)
    return count


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    cases = [
        ("SGD", ("StepLR", dict(step_size=2, gamma=.8))),
        ("momentum", ("MultiStepLR", dict(milestones=[0, 3, 3, 6], gamma=.7))),
        ("Adam", ("ExponentialLR", dict(gamma=.9))),
        ("AdamW", ("LinearLR", dict(start_factor=.2, total_iters=6))),
        ("momentum", ("ConstantLR", dict(factor=.8, total_iters=4))),
        ("Adam", ("CosineAnnealingLR", dict(T_max=3, eta_min=.001))),
        ("AdamW", ("SequentialLR", {})),
        ("AdamW", ("ReduceLROnPlateau", dict(factor=.5, patience=0, cooldown=1,
                                           min_lr=[.012, .001, .0008]))),
        ("SGD", ("ReduceLROnPlateau", dict(factor=.1, patience=1, min_lr=.001))),
    ]
    check = Compare()
    steps = sum(trajectory(check, name, schedule) for name, schedule in cases)
    print(f"PyTorch {torch.__version__}, {steps} grouped updates, {check.values:,} values, "
          f"max absolute error {check.peak:.6g}")
    print("All eager and recorded Boros parameters and optimizer buffers matched byte for byte")


if __name__ == "__main__":
    main()
