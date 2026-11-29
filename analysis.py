# Superconductor Tc: mean, least squares, ridge, PCR, kNN and boosting under random,
# material-grouped and element-set-grouped 5-fold CV.
# Run with: python analysis.py          cross-validation and the checks against the paper
#           python analysis.py --test   scores the sealed test set at the settings CV chose

import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.spatial.distance import cdist
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

SEED = 4020  # picked before looking at any results
FOLDS = 5
REPEATS = 5
BOOT_DRAWS = 2000
TEST_SHARE = 0.2
LAMBDAS = np.logspace(-3, 6, 37)
KS = np.arange(1, 51)
COMPONENTS = np.arange(1, 82)
DEPTHS = (4, 8, 12)
TREES = (250, 500, 1000)
BOOSTING = dict(
    learning_rate=0.05,
    subsample=0.5,
    colsample_bytree=0.5,
    min_child_weight=1,
    tree_method="hist",
    n_jobs=-1,
    random_state=SEED,
)
# the setting Hamidieh (2018) tuned, used only for the check against the paper
PAPER_BOOSTING = dict(BOOSTING, learning_rate=0.02, max_depth=16, n_estimators=374)
SCHEMES = ("random", "grouped", "element")

ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT / "data" / "superconductivity.zip"
OUT = ROOT / "results"
DATA_URL = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"


def load_data():
    if not ZIP_PATH.exists():
        ZIP_PATH.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as z:
        inputs = pd.read_csv(z.open("train.csv"))
        formulas = pd.read_csv(z.open("unique_m.csv"))
    y = inputs.pop("critical_temp").to_numpy()
    assert (y == formulas["critical_temp"].to_numpy()).all()  # both files are in the same row order
    names = formulas["material"].to_numpy()

    # rows with identical inputs count as one material, however the formula is spelled
    groups = inputs.groupby(list(inputs.columns), sort=False).ngroup().to_numpy()
    assert pd.Series(groups).groupby(names).nunique().max() == 1  # each formula is inside one group

    # the set of elements in each formula, for the stricter grouping
    fractions = formulas.drop(columns=["critical_temp", "material"])
    keys = fractions.gt(0).apply(lambda row: "-".join(fractions.columns[row.to_numpy()]), axis=1)
    element_sets = pd.factorize(keys)[0]
    assert pd.Series(element_sets).groupby(groups).nunique().max() == 1  # each material has one element set
    return inputs, y, groups, element_sets, keys.to_numpy(), names


def repeat_stats(y, groups):
    tc = pd.Series(y).groupby(groups)
    repeated = (tc.transform("size") > 1).to_numpy()
    gap = y - tc.transform("mean").to_numpy()
    sd = tc.std().dropna()
    return {
        "repeated_rows": int(repeated.sum()),
        "repeated_materials": int(len(sd)),
        "median_tc_sd": float(sd.median()),
        "p90_tc_sd": float(sd.quantile(0.9)),
        "max_tc_sd": float(sd.max()),
        # inputs are identical on these rows, so no model can beat each material's own mean
        "floor_rmse_repeated_rows": float(np.sqrt(np.mean(gap[repeated] ** 2))),
        "floor_rmse_all_rows": float(np.sqrt(np.mean(gap**2))),
    }


def check_against_paper(X, y, fit_predict):
    # Hamidieh (2018): 25 random 2/3 - 1/3 splits of all rows, square root of the mean test MSE
    rng = np.random.default_rng([SEED, 0])
    n_test = len(y) // 3
    mses, r2s = [], []
    for _ in range(25):
        order = rng.permutation(len(y))
        test, train = order[:n_test], order[n_test:]
        pred = fit_predict(X[train], y[train], X[test])
        mses.append(np.mean((pred - y[test]) ** 2))
        r2s.append(np.corrcoef(pred, y[test])[0, 1] ** 2)  # the paper's R2 is squared correlation
    return {
        "rmse": float(np.sqrt(np.mean(mses))),
        "rmse_sd_over_splits": float(np.std(np.sqrt(mses), ddof=1)),
        "r2": float(np.mean(r2s)),
    }


def paper_least_squares(Xtr, ytr, Xte):
    scaler = StandardScaler().fit(Xtr)
    return LinearRegression().fit(scaler.transform(Xtr), ytr).predict(scaler.transform(Xte))


def paper_boosting(Xtr, ytr, Xte):
    return xgb.XGBRegressor(**PAPER_BOOSTING).fit(Xtr, ytr).predict(Xte)


def seal_test_rows(groups):
    rng = np.random.default_rng([SEED, 1])
    shuffled = rng.permutation(np.unique(groups))
    sealed = shuffled[: round(TEST_SHARE * len(shuffled))]
    return np.isin(groups, sealed)


def deal_folds(groups, rng):
    # deal whole groups into folds like cards
    shuffled = rng.permutation(np.unique(groups))
    fold_of_group = np.zeros(groups.max() + 1, dtype=int)
    fold_of_group[shuffled] = np.arange(len(shuffled)) % FOLDS
    return fold_of_group[groups]


def share_with_relative_in_training(dealt, related, scheme):
    # share of rows with a row of the same `related` group on the training side
    shares = []
    for r in range(REPEATS):
        folds = deal_folds(dealt, np.random.default_rng([SEED, 2, scheme, r]))
        folds_per_group = pd.Series(folds).groupby(related).transform("nunique").to_numpy()
        shares.append((folds_per_group > 1).mean())
    return float(np.mean(shares))


def fold_sizes(dealt, scheme):
    sizes = [np.bincount(deal_folds(dealt, np.random.default_rng([SEED, 2, scheme, r]))) for r in range(REPEATS)]
    return [int(np.min(sizes)), int(np.max(sizes))]


# each model returns predictions for the validation rows, one column per setting
def fit_mean(Xtr, ytr, Xva):
    return np.full((len(Xva), 1), ytr.mean())


def fit_least_squares(Xtr, ytr, Xva):
    return LinearRegression().fit(Xtr, ytr).predict(Xva)[:, None]


def fit_ridge(Xtr, ytr, Xva):
    return np.column_stack([Ridge(alpha=lam).fit(Xtr, ytr).predict(Xva) for lam in LAMBDAS])


def fit_pcr(Xtr, ytr, Xva):
    # least squares on the first M principal components, for every M at once
    _, s, vt = np.linalg.svd(Xtr, full_matrices=False)
    gamma = (Xtr @ vt.T).T @ (ytr - ytr.mean()) / s**2
    return ytr.mean() + np.cumsum((Xva @ vt.T) * gamma, axis=1)


def fit_knn(Xtr, ytr, Xva):
    dist = cdist(Xva, Xtr)
    # stable sort so ties between identical rows always break the same way
    nearest = np.argsort(dist, axis=1, kind="stable")[:, : KS.max()]
    return np.cumsum(ytr[nearest], axis=1) / KS  # average of the first k neighbours, for every k


def fit_boosting(Xtr, ytr, Xva):
    # one fit per depth, read off at each tree count; no early stopping, so the held-out fold is never used
    columns = []
    for depth in DEPTHS:
        model = xgb.XGBRegressor(max_depth=depth, n_estimators=max(TREES), **BOOSTING).fit(Xtr, ytr)
        columns += [model.predict(Xva, iteration_range=(0, trees)) for trees in TREES]
    return np.column_stack(columns)


MODELS = {
    "mean": (fit_mean, [np.nan]),
    "least squares": (fit_least_squares, [np.nan]),
    "ridge": (fit_ridge, LAMBDAS),
    "pcr": (fit_pcr, COMPONENTS),
    "knn": (fit_knn, KS),
    "boosting": (fit_boosting, [f"depth {d}, {t} trees" for d in DEPTHS for t in TREES]),
}


def label(setting):
    return setting if isinstance(setting, str) else round(float(setting), 4)


def out_of_fold(X, y, folds):
    preds = {name: np.zeros((len(y), len(settings))) for name, (_, settings) in MODELS.items()}
    for k in range(FOLDS):
        train, valid = folds != k, folds == k
        scaler = StandardScaler().fit(X[train])  # learned inside the fold only
        Xtr, Xva = scaler.transform(X[train]), scaler.transform(X[valid])
        for name, (fit, _) in MODELS.items():
            preds[name][valid] = fit(Xtr, y[train], Xva)
    return preds


def run_cv(X, y, groups, element_sets):
    # random folds are the same dealing with every row as its own group
    dealt = {"random": np.arange(len(y)), "grouped": groups, "element": element_sets}
    preds = {}
    for s, scheme in enumerate(SCHEMES):
        runs = []
        for r in range(REPEATS):
            folds = deal_folds(dealt[scheme], np.random.default_rng([SEED, 2, s, r]))
            assert pd.Series(folds).groupby(dealt[scheme]).nunique().max() == 1
            runs.append(out_of_fold(X, y, folds))
            print(f"  {scheme} repeat {r + 1} done", flush=True)
        for name in MODELS:
            preds[scheme, name] = np.stack([run[name] for run in runs])  # repeats x rows x settings
    return preds


def tune(preds, y):
    # the fold-weighted loss from 4A is the same as the MSE over all out-of-fold rows
    picks, chosen, curves = {}, {}, []
    for (scheme, name), p in preds.items():
        mse = ((p - y[None, :, None]) ** 2).mean(axis=1)  # repeats x settings
        best = mse.mean(axis=0).argmin()
        settings = MODELS[name][1]
        picks[scheme, name] = p[:, :, best]
        chosen[scheme, name] = {
            "setting": settings[best],
            "setting_index": int(best),
            "at_grid_edge": len(settings) > 1 and best in (0, len(settings) - 1),
            "setting_per_repeat": [label(settings[i]) for i in mse.argmin(axis=1)],
        }
        rmse = np.sqrt(mse)
        for j, setting in enumerate(settings):
            curves.append(
                {
                    "scheme": scheme,
                    "model": name,
                    "setting": setting,
                    "rmse_mean": rmse[:, j].mean(),
                    "rmse_sd": rmse[:, j].std(ddof=1),
                }
            )
    return picks, chosen, pd.DataFrame(curves)


def bootstrap(picks, y, groups, tag):
    # resample whole groups, not rows, using the same draws for every model and scheme
    keys = list(picks)
    labels = pd.factorize(groups)[0]
    n_groups = labels.max() + 1
    rows_per_group = np.bincount(labels)
    sse = np.stack(
        [np.bincount(labels, weights=(picks[key][r] - y) ** 2) for key in keys for r in range(REPEATS)],
        axis=1,
    )
    rng = np.random.default_rng([SEED, tag])
    draws = np.zeros((BOOT_DRAWS, len(keys)))
    for b in range(BOOT_DRAWS):
        counts = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
        rmse = np.sqrt(counts @ sse / (counts @ rows_per_group))
        draws[b] = rmse.reshape(len(keys), REPEATS).mean(axis=1)
    return {key: draws[:, i] for i, key in enumerate(keys)}


def rmse_per_repeat(pred, y):
    return np.sqrt(((pred - y) ** 2).mean(axis=1))


def summary_table(picks, chosen, draws, draws_sets, y, groups):
    repeated = pd.Series(groups).groupby(groups).transform("size").to_numpy() > 1
    rows = []
    for (scheme, name), pred in picks.items():
        rmse = rmse_per_repeat(pred, y)
        rows.append(
            {
                "scheme": scheme,
                "model": name,
                "setting": chosen[scheme, name]["setting"],
                "setting_index": chosen[scheme, name]["setting_index"],
                "at_grid_edge": chosen[scheme, name]["at_grid_edge"],
                "rmse_mean": rmse.mean(),
                "rmse_sd_over_repeats": rmse.std(ddof=1),
                "ci_low": np.percentile(draws[scheme, name], 2.5),
                "ci_high": np.percentile(draws[scheme, name], 97.5),
                # the same, resampling element sets instead of materials
                "ci_low_sets": np.percentile(draws_sets[scheme, name], 2.5),
                "ci_high_sets": np.percentile(draws_sets[scheme, name], 97.5),
                "rmse_repeated_rows": rmse_per_repeat(pred[:, repeated], y[repeated]).mean(),
                "setting_per_repeat": chosen[scheme, name]["setting_per_repeat"],
            }
        )
    return pd.DataFrame(rows)


def paired_table(picks, draws, draws_sets, y):
    pairs = []
    for scheme in SCHEMES:
        pairs.append(((scheme, "ridge"), (scheme, "least squares")))
        pairs.append(((scheme, "pcr"), (scheme, "ridge")))
        pairs.append(((scheme, "knn"), (scheme, "ridge")))
        pairs.append(((scheme, "boosting"), (scheme, "ridge")))
        pairs.append(((scheme, "boosting"), (scheme, "knn")))
    for name in MODELS:
        pairs.append((("grouped", name), ("random", name)))
        pairs.append((("element", name), ("random", name)))
        pairs.append((("element", name), ("grouped", name)))
    rows = []
    for a, b in pairs:
        diff = rmse_per_repeat(picks[a], y) - rmse_per_repeat(picks[b], y)
        boot, boot_sets = draws[a] - draws[b], draws_sets[a] - draws_sets[b]
        rows.append(
            {
                "a": " ".join(a),
                "b": " ".join(b),
                "diff_mean": diff.mean(),
                "diff_sd_over_repeats": diff.std(ddof=1),
                "ci_low": np.percentile(boot, 2.5),
                "ci_high": np.percentile(boot, 97.5),
                "ci_low_sets": np.percentile(boot_sets, 2.5),
                "ci_high_sets": np.percentile(boot_sets, 97.5),
            }
        )
    return pd.DataFrame(rows)


def score_test(dev, test, summary):
    # refit each model on the whole development set at the setting CV chose, then score the sealed rows
    scaler = StandardScaler().fit(dev["X"])
    Xdev, Xtest = scaler.transform(dev["X"]), scaler.transform(test["X"])
    y = test["y"]
    labels = pd.factorize(test["groups"])[0]
    n_groups = labels.max() + 1
    subsets = {"all": np.ones(len(y), dtype=bool), "seen": ~test["unseen"], "unseen": test["unseen"]}

    # resample test materials, with the same draws for every model
    rng = np.random.default_rng([SEED, 5])
    counts = np.array([np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups) for _ in range(BOOT_DRAWS)])

    def boot_rmse(pred, mask):
        sse = np.bincount(labels[mask], weights=(pred[mask] - y[mask]) ** 2, minlength=n_groups)
        n = np.bincount(labels[mask], minlength=n_groups)
        return np.sqrt(counts @ sse / (counts @ n))

    preds = {}
    for name, (fit, _) in MODELS.items():
        out = fit(Xdev, dev["y"], Xtest)
        for scheme in SCHEMES:
            preds[name, scheme] = out[:, int(summary.loc[(scheme, name), "setting_index"])]

    rows, boots = [], {}
    for (name, scheme), pred in preds.items():
        row = {
            "model": name,
            "chosen_by": scheme,
            "setting": summary.loc[(scheme, name), "setting"],
            "cv_rmse": summary.loc[(scheme, name), "rmse_mean"],
        }
        for subset, mask in subsets.items():
            boots[name, scheme, subset] = boot_rmse(pred, mask)
            row[f"{subset}_rmse"] = np.sqrt(np.mean((pred[mask] - y[mask]) ** 2))
            row[f"{subset}_ci_low"] = np.percentile(boots[name, scheme, subset], 2.5)
            row[f"{subset}_ci_high"] = np.percentile(boots[name, scheme, subset], 97.5)
        rows.append(row)

    paired = []
    for a, b in (("knn", "ridge"), ("boosting", "ridge"), ("boosting", "knn")):
        for subset, mask in subsets.items():
            diff = boots[a, "grouped", subset] - boots[b, "grouped", subset]
            paired.append(
                {
                    "a": a,
                    "b": b,
                    "subset": subset,
                    "diff": np.sqrt(np.mean((preds[a, "grouped"][mask] - y[mask]) ** 2))
                    - np.sqrt(np.mean((preds[b, "grouped"][mask] - y[mask]) ** 2)),
                    "ci_low": np.percentile(diff, 2.5),
                    "ci_high": np.percentile(diff, 97.5),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(paired)


def main():
    start = time.time()
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    inputs, y, groups, element_sets, keys, names = load_data()
    X = inputs.to_numpy()

    sealed = seal_test_rows(groups)
    assert not set(groups[sealed]) & set(groups[~sealed])
    # test rows whose combination of elements never appears in the development set (inputs only, no Tc)
    unseen = ~np.isin(element_sets[sealed], element_sets[~sealed])

    if "--test" in sys.argv:
        summary = pd.read_csv(OUT / "summary.csv").set_index(["scheme", "model"])
        dev = {"X": X[~sealed], "y": y[~sealed]}
        test = {"X": X[sealed], "y": y[sealed], "groups": groups[sealed], "unseen": unseen}
        table, paired = score_test(dev, test, summary)
        table.to_csv(OUT / "test.csv", index=False, float_format="%.4f")
        paired.to_csv(OUT / "test_paired.csv", index=False, float_format="%.4f")

        # how far each unseen element set is from the nearest development set, in elements added or removed
        dev_sets = {frozenset(k.split("-")) for k in keys[~sealed]}
        unseen_keys = pd.unique(keys[sealed][unseen])
        distance = np.array([min(len(frozenset(k.split("-")) ^ d) for d in dev_sets) for k in unseen_keys])
        test_facts = {
            "rows": int(sealed.sum()),
            "materials": int(len(np.unique(groups[sealed]))),
            "unseen_rows": int(unseen.sum()),
            "unseen_materials": int(len(np.unique(groups[sealed][unseen]))),
            "unseen_element_sets": int(len(unseen_keys)),
            "unseen_sets_one_element_from_development": float(np.mean(distance == 1)),
        }
        (OUT / "test_facts.json").write_text(json.dumps(test_facts, indent=2) + "\n")
        print(table.round(3).to_string(index=False))
        print(paired.round(3).to_string(index=False))
        print(f"done in {time.time() - start:.0f} s")
        return

    spellings = pd.Series(names).groupby(groups).nunique()
    set_sizes = pd.Series(keys).value_counts()
    facts = {
        "seed": SEED,
        "rows": len(y),
        "inputs": X.shape[1],
        "formula_names": int(pd.Series(names).nunique()),
        "materials": int(len(np.unique(groups))),
        "materials_with_several_spellings": int((spellings > 1).sum()),
        "rows_in_those_materials": int(np.isin(groups, spellings[spellings > 1].index).sum()),
        "exact_duplicate_rows": int(inputs.assign(tc=y).duplicated().sum()),
        "element_sets": int(len(set_sizes)),
        "largest_element_sets": {k: int(v) for k, v in set_sizes.head(5).items()},
        "single_row_element_sets": int((set_sizes == 1).sum()),
        "tc_min": float(y.min()),
        "tc_median": float(np.median(y)),
        "tc_mean": float(y.mean()),
        "tc_sd": float(y.std(ddof=1)),
    }

    # these checks use all rows, but nothing is tuned or chosen from them
    facts["repeats_all_rows"] = repeat_stats(y, groups)
    facts["paper_check"] = check_against_paper(X, y, paper_least_squares)
    facts["paper_check_boosting"] = check_against_paper(X, y, paper_boosting)
    print(json.dumps(facts, indent=2), flush=True)

    facts.update(
        sealed_rows=int(sealed.sum()),
        sealed_materials=int(len(np.unique(groups[sealed]))),
        sealed_unseen_rows=int(unseen.sum()),
        sealed_unseen_materials=int(len(np.unique(groups[sealed][unseen]))),
        dev_rows=int((~sealed).sum()),
        dev_materials=int(len(np.unique(groups[~sealed]))),
        dev_element_sets=int(len(np.unique(element_sets[~sealed]))),
    )

    # everything below only ever sees the development rows
    X, y, groups, element_sets = X[~sealed], y[~sealed], groups[~sealed], element_sets[~sealed]
    n = len(y)
    facts["repeats_dev_rows"] = repeat_stats(y, groups)
    facts["share_with_copy_in_training_random_folds"] = share_with_relative_in_training(np.arange(n), groups, 0)
    facts["share_with_element_set_in_training"] = {
        "random": share_with_relative_in_training(np.arange(n), element_sets, 0),
        "grouped": share_with_relative_in_training(groups, element_sets, 1),
        "element": share_with_relative_in_training(element_sets, element_sets, 2),
    }
    facts["element_fold_rows_min_max"] = fold_sizes(element_sets, 2)

    preds = run_cv(X, y, groups, element_sets)
    picks, chosen, curves = tune(preds, y)
    draws = bootstrap(picks, y, groups, 3)
    draws_sets = bootstrap(picks, y, element_sets, 4)
    summary = summary_table(picks, chosen, draws, draws_sets, y, groups)
    paired = paired_table(picks, draws, draws_sets, y)

    (OUT / "facts.json").write_text(json.dumps(facts, indent=2) + "\n")
    summary.to_csv(OUT / "summary.csv", index=False, float_format="%.4f")
    paired.to_csv(OUT / "paired.csv", index=False, float_format="%.4f")
    curves.to_csv(OUT / "tuning.csv", index=False, float_format="%.4f")

    print(summary.drop(columns="setting_per_repeat").round(3).to_string(index=False))
    print(paired.round(3).to_string(index=False))
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
