# Plan: databricks-recommender-two-tower

Step 2 on the recommender maturity curve, after [recommender-system-starter](https://github.com/jacheung/databricks-blueprints/tree/main/solutions/recommender-system-starter).

## The message: what data unlocks a two-tower model

The starter needs only **transactions per user and cart contents**: ALS learns from who bought what, MBA from what
is bought together. Neither can say anything about an item nobody has bought yet, or a user with one order.

A two-tower model learns from **user features and item features**, not just IDs. A DNN maps those features to
vectors, so the patterns it learns (this kind of user likes this kind of item) carry over to new items, sparse users
and guests. That only works if you have the data, so the README leads with it:

| Dataset | Grain | Columns that matter | Starter needs it? | What it unlocks |
|---|---|---|---|---|
| Interactions | one row per event | `user_id`, `product_id`, `event_type`, `event_time` | yes (orders, carts) | the labels, for both |
| Item attributes | one row per product | `category`, `brand`, `price`, `title`, `launch_date` | no | the item tower generalizes: new items get good vectors on day one |
| User attributes | one row per user | `region`, `age_band`, `loyalty_tier`, `signup_date` (tenure as of each event) | no | the user tower generalizes: sparse and new users |
| Timestamps on all of it | | `event_time`, features as of each event | no (random split) | point-in-time training, so training matches serving |
| Clickstream (stage 3) | one row per event | `session_id`, `event_type`, `product_id`, `event_time` | no | what the user wants right now; guests without history |

**Prove it with an ablation, not a claim.** `06_evaluate` reports the same metric for each step on the same test
set, overall and on the slices where features should matter:

| Model | Hit@10 all | Cold-start items | Sparse users (≤ 2 orders) | Guests | Cart non-empty | After cross-category cart add |
|---|---|---|---|---|---|---|
| Popularity | 0.0019 | 0.0000 | 0.0026 | 0.0014 | 0.0018 | 0.0059 |
| ALS (starter) | 0.0009 | n/a | 0.0013 | n/a | 0.0005 | 0.0020 |
| Two-tower, IDs only | | | | | | |
| + item features | | | | | | |
| + user features | | | | | | |
| + cart (request) | | | | | | |
| + session features (stage 3) | | | | | | |

Popularity (S5, `fevm-jon`, 2026-12-31): 34 hits of 17,480; 0 of 2,688 cold-start, 10 of 3,837 sparse, 10 of
7,007 guests, 13 of 7,410 cart non-empty, 3 of 509 cross-category. Products are ranked by `add_to_cart` events
before the cutoff, ties by `product_id`, so items unseen before the cutoff come last and cold-start gets 0.

ALS (S13, `fevm-jon`, run 814775873614487, 2026-12-31): 16 hits of 17,480; 5 of 3,837 sparse, 4 of 7,410 cart
non-empty, 1 of 509 cross-category. Implicit ALS as in the starter (`lib/als.py`): signed-in orders before the cutoff,
rated by the share of the user's ordered items. Hyperparameters tuned on a validation split: add_to_carts in the 14
days before the test window (validation cutoff 2025-06-02, 17,437 events, orders and events from the cutoff on
dropped first). Grid of 24 points: alpha {1, 10, 40, 100} x rank {10, 32, 64} x regParam {0.01, 0.1}, maxIter 10 fixed.
Chosen by validation Hit@10 "all": alpha 10, rank 10, regParam 0.1 (0.0013, 23 hits; ties go to the earlier point).
Validation hits across the grid range 0.0007 to 0.0013, i.e. 12 to 23 hits, so most differences are a handful of
events. The test row is one retrain on all orders before the cutoff. It has factors for 12,104 users and 47,037
items; 8,974 test events have a user with factors. Guests, users without orders and items nobody ordered get no
score, so they count as misses in "all" and their cells are n/a. ALS is below popularity on every slice it has a
number for, with or without tuning.

**What a hit is.** A test event is each `add_to_cart` after the cutoff (2025-06-16, the last 14 days), scored at its
`event_time` with features as of just before it; the cart is the items added earlier in the same session.
Candidates are all products launched by that day, minus the cart. Hit@10 is the share of test events whose added
item is in the top 10. Training uses the same label (`add_to_cart` before the cutoff).

### Signal budget

Test events per slice, counted on the generated tables (`fevm-jon`, 2026-12-30). Rough threshold at Hit@10 ≈ 0.2,
95%: ~3,000 events to read a 2-point lift, ~500 for a 10-point lift (unpaired; `06_evaluate` compares models on the
same events, which is tighter).

| Slice | Definition | Test events | Row it should move | Baseline | Expected effect | Looks fake if |
|---|---|---|---|---|---|---|
| All | every test `add_to_cart` | 17,480 (4,197 users) | every row | popularity | each row ≥ the one above | a row wins by > 2× with no slice explaining it |
| Cold-start items | item has no events before the cutoff | 2,688 | + item features | IDs only | large: IDs only can't score unseen items | IDs only scores well here (leaked ID) |
| Sparse users | signed in, ≤ 2 orders before the cutoff (1,499 with 0) | 3,837 | + user features | + item features | moderate | user features beat history for heavy users too (profile is a lookup table) |
| Guests | `user_id` is null | 7,007 | + cart, stage 3 | popularity | small until stage 3 | guests beat signed-in users |
| Cart non-empty | an item was already in the cart | 7,410 | + cart | + user features | moderate: the cart gives the session's category | — |
| After cross-category cart add | a different-category item was already in the cart (stands in for complements) | 509 | + cart | + user features | ≥ 10 points (`COMPLEMENT_RATE` 0.6) | lift only on this slice and < 5 points: too noisy to read, see the complements decision |

Cold-start "launched after the cutoff" has only 227 events, too few to read, so the slice uses "no events before
the cutoff". The "+ cart" row also lifts all events through session category intent, which overlaps with stage 3:
read the stage 3 row against "+ cart", not "+ user features".

**The simulator has to plant the signal each dataset is supposed to unlock.** If preferences are drawn independently
of the user profile, user features add nothing and the table shows it. So: user attributes shift category, brand and
price preferences; items launch partway through the history (cold start); sessions carry an intent (stage 3).

## Data: ESCI, what real-time search builds from it, and what this adds

Self-contained: the generator is ported from
[databricks-real-time-search](https://github.com/jacheung/databricks-real-time-search)'s `data/` track into this
blueprint's `lib/` and extended here, with no dependency on that repo. Keep the same table names and event schema
(`rts_shared.events.EVENT_FIELDS`) so the two can share one UC schema, or merge, later.

![ESCI products and judgements become the Products, Queries and Judgements tables; with a new Users table they feed
the session simulator, which writes Session events, from which Orders are derived; Products, Session events, Orders
and Users then join into item features, training labels, session features (stage 3, through Kafka) and user
features](docs/data_flow.svg)

| Table | Source | What it holds | Status here |
|---|---|---|---|
| `products.parquet` | ESCI | `product_id`, title, description, bullet points, brand, color, locale | as is (pinned commit + sha256) |
| `examples.parquet` | ESCI | `query_id`, query, `product_id`, E/S/C/I label, split | as is |
| `products` | RTS `catalog_prep` | ESCI products judged for the query subset (~170K for 10K queries) + `category` (query vote, `ai_classify` snapshot) + synthetic `price` | port, **add `launch_date`** |
| `queries` | RTS `catalog_prep` | `query_id`, query, `category` | port as is |
| `esci_labels` | RTS `catalog_prep` | one row per (query, product) judgement, label, NDCG gain | port as is |
| `users` | **new** | `user_id`, region, age band, loyalty tier, `signup_date` | **new**: the attributes shift each user's home categories; 30% sign up during the history |
| `session_events` | RTS `clickstream_sim` | search, click, add_to_cart; 45 days; 20K users, 40% guest sessions | port, **add browse sessions, `purchase` events, ~180 days** |
| `orders` | **new** | `order_id`, `user_id`, basket, `order_time` | **new**: grouped from `purchase` events |
| `sim_sessions` | RTS `clickstream_sim` | the planted intent per session | port as is; evaluation only, never a feature |

What ESCI and the RTS simulator don't give us, and why each matters:

- **User attributes.** RTS users already have a long-term "home intent" (category, brand, price tier), but nothing
  observable that predicts it. Here region and age set a prior over categories, and each user draws one to three
  home categories from it, with their own brand and price level. Attributes narrow a user down; only their history
  pins them down. So user features should help sparse and new users, while ID embeddings win for heavy users.
- **Activity and signups.** Sessions per user are long-tailed (lognormal), and 30% of users sign up partway through,
  so the sparse-user and new-user slices are real. Browse sessions favour popular items, so popularity is a real
  baseline.
- **Complements.** A carted item, never one that was only viewed, can pull in a complement: a cross-category ESCI pair
  where one query judged one product Exact and the other Complement (dash cam → mount). Same-category pairs are mostly
  substitutes and are dropped. So "in cart" means more than "viewed", and the cart carries a signal that profile and
  history don't. It is thin: ~6K products have complements, ~5% of cart adds.
- **Purchases and orders.** RTS events stop at `add_to_cart`. Purchases give the strongest label, purchase-history
  features and baskets for cart recommendations.
- **`launch_date`.** Items that enter partway through the history give the test set cold-start items.
- **Browse sessions.** RTS sessions are all search-driven, and only products judged for a query are ever clicked
  (which inflates popularity). Cart and home-page recommendations need sessions that browse by category too.
- **~180 days** for 90-day purchase windows, and **a temporal split** from the start.
- **Catalog scale** stays as in RTS (the 10K-query subset) until the tracer bullet works.

**Goal beyond this blueprint:** one app on the same data that does **search and cart recommendations**.

### Reproducibility requirements for `00_generate_data.py`

With the same code, dependencies, inputs and configuration, two clean builds must produce the same rows and
train/test assignments, even on different days or with different Spark partitioning. Compare logical rows in
stable key order. Delta file names and physical row order can vary.

Carry over the safeguards from [real-time search](https://github.com/jacheung/databricks-real-time-search/tree/main/data)
and extend them to users, launches, purchases and orders.

- **Pin ESCI.** Port the full commit ID (`1ebba06…`), file sizes and SHA-256 checksums from `rts_data.sources`.
  Verify both downloads and cached files before use. Stop on a mismatch.
- **Freeze category labels.** Commit the query and product classification snapshots in `snapshots/`. Validate keys
  and categories against the configuration. The default build must make zero LLM calls. If coverage changes,
  explicitly classify missing rows, export in stable key order and review the snapshot diff before using it.
  Re-exporting unchanged labels must produce identical bytes.
- **Make sampling deterministic.** Version the query subset rules, seed, simulation parameters and dependency
  versions. Sort inputs by stable keys before sampling, break ties explicitly and derive per-entity randomness
  from the seed and stable IDs. Preserve event IDs and millisecond timestamps. Order basket items deterministically.
- **Fix the timeline.** Configure the UTC history window and split cutoff explicitly. Use the same split for every
  baseline and stage. For live demos, shift a separate copy of all related timestamps by one offset so the
  original history and evaluation cohorts stay intact.
- **Record each build.** Save the code revision, source and snapshot versions, resolved parameters, row counts
  and per-table checksums alongside the run so a changed dataset can be traced back to its inputs.

Write tests first. Port the RTS source, snapshot and simulator tests. On a small fixture, rebuild with shuffled
inputs and compare every table and split. Test that bad checksums and stale labels fail, no event predates its
product launch, orders match purchases, and profile attributes predict preferences. Before scaling up, repeat
the build on Databricks with different partition counts and compare the recorded checksums.

## Model

| | Choice | Why |
|---|---|---|
| Towers | `[ID emb ‖ features] → 2-layer MLP → L2-norm`, **D = 64** | ported from the old `03_two_tower`; deeper towers are in the parking lot |
| Loss | in-batch softmax, temperature 0.05, logQ correction | in-batch negatives over-penalize popular items, and popularity is a real baseline |
| Cold start | item ID dropout (~10%) to a reserved `<unk>`; unseen items get `<unk>` | the item tower has to lean on features, which the cold-start slice measures |
| Guests | reserved `<guest>` user id, trained on anonymous sessions | decided earlier |
| Label | `add_to_cart` | see decisions |
| Compute | one AI Runtime GPU (A10) | 20K users × 170K items is small |

Inputs each ablation row adds (`stage`/row parameter in `02`–`06` picks the list):

| Row | User tower | Item tower |
|---|---|---|
| IDs only | `user_id` | `product_id` |
| + item features | — | category, brand (top-K vocab, rest `<other>`), log price, days since launch |
| + user features | region, age band, loyalty tier, tenure days; 90-day category counts, avg price, order count | — |
| + cart | mean of the cart items' ID embeddings (shared with the item tower), cart category multi-hot | — |
| + session (stage 3) | session category counts, or last-N viewed if the spike allows | — |

### Train/serve parity: one training row vs one request

| Field | Training (as of just before the labelled `add_to_cart`) | Serving | Trap |
|---|---|---|---|
| `user_id` | event's `user_id`, null → `<guest>` | request field (also sent as `RequestSource`, lookup keys are stripped) | guest embedding left at random init |
| region, age band, tier | `users` | online store, keyed `user_id` | — |
| tenure days | event date − `signup_date` | request time − `signup_date` | computed at training cutoff instead of event time |
| 90-day category counts, avg price, order count | point-in-time window from `fe.create_training_set` | online store (materialized windows) | 0 vs null without history; calendar-sliding windows on fixed history |
| cart | `add_to_cart` events earlier in the same session | request field (`RequestSource`) | including the labelled item itself |
| `product_id` + item features | `products` | `fe.score_batch` at indexing time | `score_batch` key spike |
| session features (stage 3) | stream features as of the event | online store via Kafka | last value includes the labelled event |

### Latency budget (p95, measured from the caller)

Target **≤ 500 ms**, aim 400 (decided 2026-12-30).

| Hop | Budget |
|---|---|
| Serving overhead (measured floor in real-time search) | 25 ms |
| Online feature lookup | 50 ms |
| User-tower forward pass | 25 ms |
| AI Search top 10 | 150 ms |
| Headroom | 250 ms |

## Layout

Follow the [scaling-forecasting](https://github.com/jacheung/databricks-blueprints/tree/main/solutions/scaling-forecasting) convention. Keep one `databricks.yml` and numbered
Databricks `.py` notebooks at the solution root so readers can walk through the workflow in order. Keep data
generation and ML in the same bundle. Revisit separate bundles if search and recommendations share a deployment.

| Location | Responsibility |
|---|---|
| Root notebooks | Explain each step, show feature definitions, SDK calls and model configuration, inspect sample rows and results |
| `lib/data/` | Source verification, catalog preparation, user generation, simulation and order construction |
| `lib/` | Reusable feature transformations, PyTorch towers, training loops, inference and evaluation |
| `tests/` | Unit tests and small deterministic fixtures |
| `snapshots/` | Versioned category labels used by the generator |
| `resources/` | Lakeflow Job definitions and task dependencies |

Static SVGs in the README, led by `docs/architecture.svg` (the Databricks
components, in the style of the real-time search architecture diagram). `docs/explainer.html` is a click-through deck that
explains how two-tower works in theory (time scales; the architecture, built up one part per click; features;
training vs serving; one training row; one request),
built from the same scripts by `docs/make_explainer.py`: it inlines every frame into `docs/explainer.template.html`
and writes `docs/explainer.html` as one self-contained file you can share on its own.

```
00_generate_data        catalog, users, orders, sessions/events, temporal split
01_feature_views        online store; item + user features (DeltaTableSource + SlidingWindow); materialize
02_training_set         fe.create_training_set + point-in-time check
03_train_towers         train both towers on AI Runtime (GPU) from the training-set Delta table
04_log_and_index        fe.log_model ×2; fe.score_batch item tower → vector table → AI Search index
05_serve                user-tower endpoint: lookup → tower → AI Search top 10; latency
06_evaluate             baselines + the ablation above
── stage 3 ──
07_kafka_stream         MSK topic, fe.create_stream, replay history with original event_time
08_session_features     StreamSource + RollingWindow features
09_live_demo            freshness probes; recommendations shift after a few clicks
```

Define three jobs in `resources/`. Use Lakeflow task dependencies to run the same notebooks readers use interactively.

| Job file | Notebook order | When to run |
|---|---|---|
| `generate_data.job.yml` | `00` | Once per dataset revision |
| `train_and_serve.job.yml` | `01` → `02–06` with `stage=2` | Train on existing data without Kafka |
| `realtime_demo.job.yml` | `07` → `08` → `02–06` with `stage=3` → `09` | After batch features exist, add session features and demonstrate freshness |

`02`–`06` take a `stage` parameter that picks the feature list, so stage 3 retrains through the same code and the
stage 2 → 3 lift is a like-for-like comparison.

Starting code: the old `03_two_tower.ipynb` (towers, in-batch softmax loss, MLflow, Vector Search pyfunc) at
`main:solutions/recommender-system-end-to-end/03_two_tower.ipynb`. Port the model and loss; its Ray Train / Tune
harness is replaced by AI Runtime.

## Decisions so far

- Retrieval: **AI Search** for now (see the benchmark milestone).
- Training: **AI Runtime** (serverless GPU).
- **The cart is part of the request.** The caller sends `user_id`, `session_id` and the items in the cart (a
  `RequestSource` feature). The user tower reads the cart, so recommendations follow what's in it; training rows
  rebuild the cart from the `add_to_cart` events before each label event (point in time); AI Search excludes items
  already in the cart.
- Requests always carry a `user_id`; anonymous users get a reserved guest id. Lookup keys are stripped before the
  model, so the id is also sent as a `RequestSource` field for the ID embedding. The guest embedding is **trained**
  on anonymous sessions, not left at its random init.
- Kafka on Amazon MSK (the workspace infra deletes it every 14 days, so cost is bounded).
- Ranker over the top 200: not in scope (parking lot).
- **The cart gets its own ablation row** (2026-12-30), so its lift is read on its own rather than folded into user
  features. Each row adds one input group to the row above it, so a row's lift is its contribution given everything
  above it, in this order.
- **The label is `add_to_cart`, not `purchase`** (2026-12-30). The simulator purchases the whole cart, so with the
  cart as an input a purchase label would leak the answer (and AI Search excludes cart items, so it couldn't be
  retrieved). Purchases still feed history features.
- **Serving: the Feature Engineering SDK wins over express deployment** (2026-12-30). Use express (register from
  AI Runtime with `env_pack`, GPU endpoint) only if the spike shows `fe.log_model` supports it; otherwise a
  standard `fe.log_model` endpoint. Online store, AI Search and MSK are kept between sessions; the endpoint is
  deleted after latency and eval runs.
- **Express works with `fe.log_model`, with one step** (S2 spike, 2026-12-31; `spikes/`, job
  `spike_express_fe`). On AI Runtime (A10, AI v6, `databricks-feature-engineering` 0.16.1) a pyfunc logged with
  `fe.log_model` (Feature View training set, no `registered_model_name`: `fe.log_model` has no `env_pack`) registers
  with `mlflow.register_model(..., env_pack="databricks_model_serving")` in ~20 s, serves on a `GPU_SMALL` endpoint
  (ready in 2 min, no image build) and keeps automatic feature lookup: requests with only `user_id` returned the
  model's output for the online-store value. The step: `pip uninstall -y databricks-feature-engineering` after
  `fe.log_model` and before `register_model`. `env_pack` tars the notebook's environment, and with the FE client
  still in it the endpoint can't load the model ("databricks-feature-lookup and databricks-feature-engineering cannot
  be installed in the same python environment"); the model's requirements bring `databricks-feature-lookup`. The
  endpoint also checks the online table exists when it's created (it failed in seconds before the first
  materialization run), so `05` waits for the online tables first. **Serving path for `04`/`05`: express, GPU
  endpoint.** Teardown gotcha: deleting an online `ColumnSelection` materialization leaves its synced table and
  `_latest_view` (and, mid-run, its managed job); delete them too.
- **Dependencies** (2026-12-30): `pyproject.toml` lists minimum versions (no upper caps), `uv.lock` is committed
  and pins everything; everyone runs `uv sync --frozen`. Upgrades are their own change: `uv lock --upgrade`, fix
  what breaks, tests and data checksums green. Python follows serverless and AI Runtime (3.12 today); job
  environments in `resources/` match the lock, checked by a test.
- **Runtime and lock** (S1, 2026-12-30): serverless environment 6 and the AI v6 GPU environment (Python 3.12.3).
  The packages they preinstall (pyarrow 21.0.0, numpy, pandas, torch 2.11.0, databricks-sdk, mlflow-skinny) are held
  at those versions by `[tool.uv] constraint-dependencies`; the lock covers everything S2–S14 needs. `uv.lock` keeps
  public PyPI URLs (`scripts/lock.py` re-locks through a mirror). On env 6 with pyarrow 21 the data job matched all
  seven reference table checksums; `snapshots/reference_build.json` was refreshed for the new code hash and versions.
  Ruff skips `docs/` (hand-aligned diagram scripts).
- **Model and latency** (2026-12-30): D = 64, in-batch softmax with logQ, item ID dropout for cold start; titles
  left out (parking lot). Endpoint p95 ≤ 500 ms from the caller, aim 400.
- **Slices and signal budget** (2026-12-30): cold-start means no events before the cutoff (2,688 test events; launched
  after the cutoff is only 227); two cart columns added. Counts in the signal budget table.
- **AI Search from inside an endpoint works** (S4, 2026-12-31). A pyfunc logged with
  `resources=[DatabricksVectorSearchIndex(index_name=...)]` and served from UC got credentials automatically:
  `VectorSearchClient()` with no arguments, built in `load_context`, queried a direct-access index on a standard
  endpoint and returned 10 product ids, the planted item first (`spikes/s4_ai_search_from_endpoint.py`; first query
  247 ms round trip from a serverless job, not a p95). `05` can query AI Search from the user-tower endpoint with no
  secrets. Gotchas: UC registration needs an explicit signature (we left out `input_example`, since inferring one
  runs `predict`, which would query AI Search from the logging job); in databricks-sdk 0.122,
  `EndpointCoreConfigInput` requires `name`.
- **Complements stay thin for now** (real ESCI pairs only; ~5% of cart adds have a complement, ~3% of orders span
  categories). Revisit if the "+ cart" lift in `06_evaluate` is too small or noisy to read: simulate extra sessions
  that start from an item with complements, so the test set has enough cart → complement events to show the lift.
- **`fe.score_batch` keeps `product_id` for the model; no fallback** (S3, 2026-12-31). A probe pyfunc logged with
  `fe.log_model` on one Feature View feature (`price`, `ColumnSelection` on a `DeltaTableSource` keyed `product_id`)
  and scored with `fe.score_batch` on `(product_id, launch_ts)` received the model input columns
  **`launch_ts`, `price`, `product_id`**, with `product_id` set on all 20 rows (`spikes/s3_score_batch_keys.py`,
  serverless env 6, databricks-feature-engineering 0.16.1). So batch scoring does not strip lookup keys the way
  serving endpoints do; `04` can embed `product_id` directly. Every `df` column reaches the model, including the
  timeseries column, so the item tower must select its inputs by name. Sending the id as well, as a `RequestSource`
  feature `item_id` with `item_id` in `df`, failed in `score_batch` with `DUPLICATED_FIELD_NAME_IN_ARROW_STRUCT`
  (`item_id` passed twice, once as a `df` column and once as the feature); other ways to batch-score a
  `RequestSource` feature were not tried, since the fallback isn't needed. This doesn't
  change the user tower, which is served from an endpoint, not `score_batch`.
- **AI Search ANN recall is visibly approximate on the tracer tower; tune later** (S9, 2027-01-01). Over 20 sampled
  products, mean recall@10 of the AI Search top 10 against an exact top 10 was 0.675, and the query product was in
  its own top 10 for 0.95 of queries (exact: 1.0). The tracer tower packs vectors tightly (top-10 cosines around
  0.97). Not acted on in stage 2; revisit when tuning (a better-trained tower, index settings, `num_results`
  over-fetch) and in the retrieval benchmark (milestone 6), since it caps Hit@10 in `06_evaluate`.

## Milestones

1. **Docs.** Diagrams migrated from the sandbox into `docs/`, plus `data_flow` (done). README skeleton that leads with the data table.
2. **Data.** [Generator](00_generate_data.py) implemented. Local full builds matched the
   [reference checksums](snapshots/reference_build.json) for all seven tables with reversed catalog input order.
   The [data job](resources/generate_data.job.yml) on serverless (environment 4, Python 3.12.3) matched all seven
   reference checksums (done, 2026-12-24). Stored floats are rounded, because macOS and Linux `exp()` differ in the
   last digit. Note the checksums are computed in Python before the Delta write; `sim_sessions` was also compared
   row by row from Delta.
3. **Tracer bullet.** Tiny data, one feature per tower, every step end to end: features → training set → towers →
   `log_model` → `score_batch` → index → endpoint returns a top 10 (logged-in and guest).
4. **Stage 2.** Full batch features, scale the data, baselines and the ablation.

### Slices for milestones 3–4 (issues for buildsmith)

HITL slices are built together; AFK slices are labelled `agent-ready`. Stage 3 onwards is sliced after the stage 2
review.

| # | Slice | Type | Depends on | Done when |
|---|---|---|---|---|
| S1 | **Walking skeleton**: `pyproject.toml` + `uv.lock` (latest compatible with serverless and AI Runtime), `lib/contracts.py` (D, ids `<unk>`/`<guest>`, label, cutoff, slices, input lists per row), minimal towers, smoke tests, tiny fixture, filled `AGENTS.md`, job-env pin test | HITL | — | `uv sync --frozen && uv run ruff check . && uv run pytest -q` green; smoke tests: shape/L2-norm, 10-step overfit, toy top-K |
| S2 | Spike: express + `fe.log_model` from AI Runtime | AFK | S1 | finding written to Decisions; serving path chosen |
| S3 | Spike: `fe.score_batch` with `product_id` as key and input | AFK | S1 | finding written to Decisions |
| S4 | Spike: AI Search from inside an endpoint (index as model resource) | AFK | S1 | top 10 returned from a throwaway endpoint, endpoint deleted |
| S5 | Evaluation harness: slices, Hit@10, popularity baseline | AFK | S1 | slice counts match the signal budget table; popularity row filled |
| S6 | `01_feature_views` tracer: online store, one user + one item feature, materialized | AFK | S1 | features readable from the online store |
| S7 | `02_training_set` tracer + point-in-time and skew-trap tests | AFK | S6 | the three skew-trap tests pass |
| S8 | `03_train_towers` tracer on AI Runtime | AFK | S7 | model logged to MLflow; loss decreases |
| S9 | `04_log_and_index` tracer | AFK | S8, S2, S3 | item vectors in an AI Search index |
| S10 | `05_serve` tracer: endpoint, logged-in + guest top 10, latency | AFK | S9, S4 | p95 measured from the caller; endpoint deleted |
| S11 | `06_evaluate` tracer: IDs-only two-tower vs popularity | AFK | S5, S9 | both rows filled for every slice |
| S12 | `train_and_serve.job.yml` wiring | AFK | S10, S11 | job runs end to end on `fevm-jon` |
| S13 | ALS baseline ported from the starter | AFK | S5 | ALS row filled |
| S14 | Full inputs per row + ablation runs | AFK | S12 | every stage 2 cell filled |
| S15 | Stage 2 review against the signal budget | HITL | S13, S14 | results read, "looks fake" checks done, stage 3 sliced |
5. **Stage 3.** Kafka stream, session features, retrain with `stage=3`, freshness numbers and the live demo.
6. **Retrieval benchmark.** AI Search vs pgvector on Lakebase vs item vectors bundled in the pyfunc (in-memory
   matmul), timed from inside the same user-tower endpoint on the same item vectors. Then publish it under
   `databricks-blueprints/benchmarks/`.
7. **Later:** the shared app (search + cart recommendations).

## On Databricks

Workspace `fevm-jon`, catalog and schema `serverless_stable_jon_cheung_catalog.two_tower` (the generated data is
there). Training runs on AI Runtime (serverless GPU).

### Billable resources

The user's rule: stop what's billable when not testing, never scale-to-zero. Exceptions decided 2026-12-30 are
marked *kept*.

| Resource | Created in | Lifecycle |
|---|---|---|
| Online store (Lakebase) | `01` | *kept* between sessions |
| AI Search endpoint + index | `04` | *kept* between sessions |
| User-tower serving endpoint | `05` | deleted after the latency and eval runs; `scale_to_zero_enabled: false` while up |
| AI Runtime GPU | `03` | stops when the job ends |
| MSK (stage 3) | `07` | *kept*; the workspace infra deletes it every 14 days |

### Verify early (spikes, each before the code that depends on it)

| Spike | Question | Before | If it fails |
|---|---|---|---|
| Express + FE SDK | Does `fe.log_model` from AI Runtime accept express packaging (`env_pack="databricks_model_serving"`), keeping automatic feature lookup? | `04` | Keep `fe.log_model`, use a standard (image-build) CPU endpoint |
| `score_batch` keys | Does `fe.score_batch` on the item tower pass `product_id` to the model when it's both a lookup key and an input? | `04` | Send the id as a separate `RequestSource` field |
| AI Search from the endpoint | With the index declared as a model resource, does the endpoint get credentials to query it? | `05` | — (blocking; escalate) |
| List features (stage 3) | Can a stream give an ordered last-N list ("last 20 viewed")? | `08` | Per-category session counts keyed by `(session_id, category)`; update the diagrams |

Known skew traps become tests in `02`, not spikes: counts are 0 (not null) without history; last-value features
include the labelled event in training; batch `SlidingWindow`s slide with the calendar, so a fixed history needs a
time shift before demos.

## Diagram updates (once the build is real)

- A `--stage 2|3` flag (stage 2 drops the session column), next to the existing `--with-ranker`.
- AI Runtime in the training box of `train_vs_serve`, the cart in `request_anatomy` and the user tower; "AI Search"
  for the similarity search.
- Drop or change any feature we can't build (e.g. "last 20 viewed", image embeddings).
- Rebuild `docs/explainer.html` (`make_explainer.py`) after any change to the standalone diagrams, and consider a
  data-flow slide.
