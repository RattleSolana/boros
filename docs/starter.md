# Your first neural network

## Use your agent

Start with a coding agent that can run Python 3.11 or newer. Paste this request into the agent.

> Use the Boros skill at https://github.com/RattleSolana/boros/tree/main/.agents/skills/boros to build my first neural network. Try it on something it has never seen and show me how to use it again.

To install the [skill](../.agents/skills/boros/SKILL.md) for repeated use, choose your agent in the [Agent Skills CLI](https://github.com/vercel-labs/skills).

```sh
npx skills add RattleSolana/boros --skill boros
```

For Codex, you can also open this repository and invoke `$boros` from the checkout. For a specific task, try “Use Boros to predict variety from petal length and width in my local flowers.csv. Keep the rows private and compare against always guessing the most common variety.”

The [standalone launcher](../.agents/skills/boros/scripts/start.py) uses an installed Boros release or fetches one pinned source revision from GitHub. It checks a digest over the Python sources, notices and verdict pins before importing them. No file or model is uploaded by Boros. For an offline start, use a trusted local checkout. Python training works without a separate MCP server or compiler.

### Agents that accept a skill ZIP

If you already have a trusted `boros.zip`, import it as a skill, enable Python execution and ask “Use Boros to build my first neural network and show me a prediction.” The offline skill runs with Python 3.11+ and needs no other packages or network access.

You can also ask a coding agent to build the ZIP for you.

> Get https://github.com/RattleSolana/boros and run scripts/package-skill.py with Python 3.11 or newer. Give me boros.zip and its SHA-256 digest.

Review the source before installing. In a hosted session the provider handles your files and tool output. Use the included example first. For private files that need to stay on your device, use a local agent.

To make the ZIP from this checkout, run

```sh
python3 -I -B scripts/package-skill.py
```

The [builder](../scripts/package-skill.py) writes `dist/boros.zip` and prints its digest. It bundles the same Python sources as the starter project, the skill instructions, notices and verdict pins. An offline project can be checked later with a separate Rattle installation.

For temporary sessions, the skill [exports](../.agents/skills/boros/scripts/export.py) a project ZIP. It contains the trained model, runner, report, recipe, preprocessing, training script and a Git ignore file. Your original CSV and prediction files stay out. Save the report digest separately. Treat the archive as private because weights, fitted statistics, class labels and column names may reveal sensitive information.

## Start from a checkout

**Start with Python 3.11 or newer.** From the [Boros checkout](../README.md), run

```sh
python3 -B -m boros project demo --out my-network
```

The network learns to tell whether a point lies inside a circle. It sees two coordinates and learns from **800 examples**. Boros saves 200 different points for a final test. On that split, guessing the most common training answer got 88 right. The network got **190 right**. Try the center `(0, 0)` and a corner `(0.95, 0.95)`. The report includes both predictions.

Save the printed `report_sha256` somewhere separate. Use that value as `$head` below. Boros trains and replays before writing a project. You can check it again after moving it.

```sh
python3 -I my-network/boros.pyz verify my-network --expect "$head"
printf 'x,y\n0.1,0.25\n0.9,0.8\n' > points.csv
python3 -I my-network/boros.pyz predict my-network points.csv --expect "$head" --out predictions.json
```

The runner writes predictions in input order to a **new** JSON file. Open `predictions.json` to see the answers. To try a different network, copy the project, edit the hidden width in `train.py` and write the new run to its own folder.

```sh
python3 -I my-network/train.py --out my-next-network
```

Run scripts and Python archives only from trusted sources. To verify someone else's results, use **your** trusted Boros installation or checkout and the report digest you agreed on. The verifier treats their training script and runner as data and never runs them.

## Replay across machines

We trained this starter with Python 3.14.7 on an Apple Silicon Mac. On a separate x86-64 Linux machine, the pinned Rattle runtime replayed all 500 updates. The independently trained networks produced identical 1,392-byte `model.bnet` files, SHA-256 `4848757c6675b2b3e93ce5eb402295bc399e86482711ec7368addbf5195ecc69`.

We also repeated the portable run and saved each state. A one-bit edit to the record at update 237 left the final model unchanged. Boros [found it in the training history](../examples/sequential_fit/README.md#check-every-starter-update). A normal project saves only the final checkpoint and schedule. Recording intermediate states is optional.

## Bring a CSV

You need a column with the answer you want to predict and numeric inputs you would know when making each prediction. For example, a grower could predict the variety of a flower from its petal measurements.

```sh
python3 -B -m boros project inspect flowers.csv --names
python3 -B -m boros project train flowers.csv --task classification \
  --features petal_length petal_width --target variety --out flowers
```

Use **classification** for categories such as varieties. Use **regression** for numbers such as yield. In the next example, the timestamp keeps the newest measurements out of training.

```sh
python3 -B -m boros project train harvest.csv --task regression \
  --features rainfall temperature --target yield --time date --out harvest
```

Use the new run's report digest for `$head`. To replay or predict with your own file, run

```sh
python3 -B -m boros project verify harvest --csv harvest.csv --expect "$head"
python3 -B -m boros project predict harvest next.csv --expect "$head" --out forecast.json
```

- `inspect` reports counts without sample rows. Add `--names` only if column names can be shared with the agent. Training needs an explicit task, target and input list. Exclude IDs, answers, post-outcome data and fields unavailable at prediction time.
- The default split keeps identical input vectors together. Use `--group customer_id` for repeated observations of one person or object. Use `--time date` for a forecast with ISO dates or numeric times. The newest times stay together, including ties. Use one split strategy per run. A group or time column cannot also be an input.
- The split aims for 20% held out. Group sizes can change that fraction. Boros learns means, scales and class labels using only the training partition. It rejects unseen classes, blank selected fields and nonfinite numeric inputs. Constant training features map to zero.
- Accuracy counts correct answers. Balanced accuracy gives each class present in the holdout equal weight. Regression reports root mean squared error in the original units and compares it with always predicting the training mean. Smaller errors are better. A weak score or a small test set calls for caution. If you use this holdout to choose settings, get fresh data for the final test.
- Supply UTF-8 CSV with one header, unique column names and 1–64 numeric inputs. The starter accepts 2–64 categories or one numeric target. Input limits are 16 MiB, 65,535 rows, 256 columns, one million cells and numeric magnitude at most 10³⁰. Predictions require just the selected feature columns, in any order.

## What stays local

The project commands make no network requests. They do not copy your CSV. A new project folder ignores its contents in Git by default. Keep it private. Learned weights, column names, fitted statistics and class names can still be sensitive. Your agent provider may see anything included in its own context, including command output.

| File | Use |
| --- | --- |
| `train.py` | Editable [Boros network](../boros/_starter.py) and training settings |
| `recipe.json` | Feature selection, task and split strategy |
| `transform.json` | Training statistics and original class labels |
| `model.bnet` | Standard Boros checkpoint with the training schedule |
| `report.json` | Held-out score, baseline, warnings and digests |
| `boros.pyz` | Source-only Python runner, including the license and notices |

## What replay means

The project command selects the [native runtime](runtime.md#build-once) when installed. A plain source checkout or the standalone runner can use [portable Python](../boros/portable.py) without a compiler, pip or third-party modules. Use `--engine portable` to request Python explicitly. In automatic mode, a failed native check stops the run. The regular `Sequential.fit` and `Sequential.verify` APIs still require Rattle.

**Portable replay is a Python consistency check.** The starter uses squared error, mini-batch SGD, ReLU hidden layers and BOROSNET1 checkpoints. Its Python implementation is unproved and intended for small jobs. It limits each pass through the training schedule to 100 million forward multiply-adds. For larger datasets or custom architectures, see [dense v2](runtime.md#dense-v2) and [autograd](autograd.md).

**Require Rattle** on an AVX2 x86-64 Linux host with the pinned runtime. This checks an existing project even when it was originally trained with portable Python.

```sh
boros project verify my-network --expect "$head" --engine rattle
```

Use `--csv PATH` with the original file for a CSV project. The verifier checks the report and file digests, reconstructs the split and transforms, replays training from initialization and recomputes the holdout metrics. The [formal contracts](verification.md#what-the-proofs-cover) cover supported Rattle operations. File selection, the Python implementation, preprocessing, metrics, report hashes and agent decisions remain outside those proofs. Replay establishes agreement with the supplied inputs and schedule. A digest alone cannot establish their origin or guarantee predictions on future data.
