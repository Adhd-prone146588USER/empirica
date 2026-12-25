# User guide

EMPIRICA answers one question: **why does this model fail for this group of cases?** It answers by
running experiments, and says so when the experiments cannot decide.

## Try the demo first

Sign in, press **Create demo project**, and follow the steps below. The data is synthetic loan data
with one hidden fault. Whenever a measurement by people is needed, **Use the demo answer** supplies
it. The diagnosis takes a few minutes.

## 1. Datasets

Upload CSV files with a header row:

- **Training data**: what the model learned from, at least 200 rows.
- **Deployment data**: more recent cases with their true outcomes, at least 300 rows; 5,000 or more
  makes the later checks decisive.

The target column needs exactly two values. Uploading under the same name creates a new version;
old versions never change. Text columns with many different values are ignored by models.

## 2. Models

| Kind | What you provide | What you can do |
|---|---|---|
| Recipe | Training data, target, model family and settings | Everything |
| Predictions made elsewhere | A dataset with a probability column | Find failing slices, evaluate, monitor. **No diagnosis**, because experiments need to retrain the model |
| Forecast | A regular time series | Backtest, compare, find failing periods. No diagnosis yet |

You cannot upload a trained model file. Such files can contain code that would run on the server.

Text, image, graph and language-model evaluations work through the second row: upload the
predictions with columns that describe each case. The raw inputs are not analysed.

## 3. Investigations

**Find failing slices.** Part of the deployment data is searched for groups with unusually many
errors. Another part confirms them. Only confirmed slices can be investigated.

**Test the causes.** Seven causes are considered:

| Cause | Meaning |
|---|---|
| Training labels are wrong | The slice was labelled incorrectly |
| Too few examples | Training data hardly covers the slice |
| A feature is silently replaced | A value reaches the live model as a default or in other units |
| Shortcut | The model relies on a clue that no longer holds |
| The relationship changed | The same inputs now lead to other outcomes |
| Model too simple | It cannot express the pattern |
| Truly hard | Even a perfect model would often be wrong here |

EMPIRICA copies your data once per cause with that fault installed, predicts what each experiment
would show, and runs the experiment that tells the most.

**Measurements.** Some experiments need people: labelling rows again, looking values up at their
source, or collecting new rows. Download the template, fill in every cell, and upload it. You can
also decline. Then the investigation continues without that evidence and may be unable to decide.

## 4. Reading the verdict

- **One cause is supported.** The experiments, not only correlations, favour it at least 10 to 1
  over every other cause, and its predictions match what was seen. It is still conditional on the
  list of causes. See the [technical report](TECHNICAL_REPORT.md) for how often this is wrong.
- **Cannot be separated.** The available experiments would not settle it, however often they were
  repeated. The page names the experiment that would help.
- **Budget exhausted.** More experiments would help, but cost more than you allowed.
- **No listed cause fits.** The results do not look like any cause. Treat this as a prompt to look
  for something new, or for two causes at once.

"Cannot tell" is common, especially on real data. It is a result: acting on a guess can make
things worse.

The **ledger** shows every experiment, also those that spoke against the conclusion. The report
export includes data and code fingerprints.

## 5. Repairs

**Rank the repairs** estimates each candidate on data already used. **Verify** then tests one on rows
nothing has touched. It is accepted only if the slice improves *and* no other group can plausibly
have become more than 3 points worse. "Inconclusive" usually means too few rows, not a bad repair.

Each further verification on the same file has to pass a stricter test. Verify the one you believe
in, not all of them.

An accepted repair can be **adopted** as the next model version. The old one stays.

If the cause lies in your data pipeline, repairing the model hides it. The verdict says what to fix
at the source.

## 6. Monitoring

A monitor compares new batches with reference data the model has not been trained on. Drift checks
need no outcomes. Error checks need the target column. Slices found in investigations are watched
separately. An alert means a change is both statistically clear and large enough to matter.

## From a script

Create an API key under **Settings**.

```bash
export H="Authorization: Bearer emp_..."
curl -H "$H" https://your.server/api/v1/projects
curl -H "$H" -F name=january -F target=defaulted -F file=@january.csv \
     https://your.server/api/v1/projects/PROJECT_ID/datasets
```

The full description of the API is in [`docs/api/openapi.json`](api/openapi.json). In development
it is also at `http://localhost:8000/api/docs`.
