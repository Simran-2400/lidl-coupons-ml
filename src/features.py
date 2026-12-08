"""Data loading and feature building for the coupon project.

Everything that turns raw receipt lines into one row per household
(or one row per household x campaign) lives here, so the notebooks
stay short and both of us use exactly the same features.
"""

from pathlib import Path

import numpy as np
import pandas as pd

TABLES = [
    "transactions",
    "products",
    "campaigns",
    "campaign_descriptions",
    "coupons",
    "coupon_redemptions",
    "demographics",
]

# Departments with at least ~1% of total spend get their own column,
# the rest are grouped into OTHER.
DEPARTMENT_GROUPS = {
    "GROCERY": "GROCERY",
    "DRUG GM": "DRUG_GM",
    "FUEL": "FUEL",
    "PRODUCE": "PRODUCE",
    "MEAT": "MEAT",
    "MEAT-PCKGD": "MEAT",
    "DELI": "DELI",
    "PASTRY": "PASTRY",
    "NUTRITION": "NUTRITION",
    "SEAFOOD": "SEAFOOD",
    "SEAFOOD-PCKGD": "SEAFOOD",
}
DEPT_COLS = [f"share_{d}" for d in
             ["GROCERY", "DRUG_GM", "FUEL", "PRODUCE", "MEAT", "DELI",
              "PASTRY", "NUTRITION", "SEAFOOD", "OTHER"]]


def load_tables(data_dir="../data"):
    """Load the Complete Journey tables, caching them as parquet files.

    The first run downloads the data with the completejourney_py package
    (about 1.5 million transaction lines), later runs read the local copy.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    missing = [t for t in TABLES if not (data_dir / f"{t}.parquet").exists()]
    if missing:
        from completejourney_py import get_data
        fresh = get_data(missing)
        for name, df in fresh.items():
            df.to_parquet(data_dir / f"{name}.parquet")
    tables = {t: pd.read_parquet(data_dir / f"{t}.parquet") for t in TABLES}

    tr = tables["transactions"].merge(
        tables["products"][["product_id", "department", "brand"]],
        on="product_id", how="left")
    tr["dept_group"] = tr["department"].map(DEPARTMENT_GROUPS).fillna("OTHER")
    tr["date"] = tr["transaction_timestamp"].dt.normalize()
    tables["transactions"] = tr
    return tables


def household_profile(tr, start=None, end=None):
    """One row per household, describing how it shopped between start and end.

    Amounts are divided by the number of weeks in the window, so profiles
    built on windows of different length stay comparable.
    """
    if start is None:
        start = tr["date"].min()
    if end is None:
        end = tr["date"].max() + pd.Timedelta(days=1)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    w = tr[(tr["date"] >= start) & (tr["date"] < end)]
    n_weeks = (end - start).days / 7

    g = w.groupby("household_id")
    prof = pd.DataFrame({
        "spend": g["sales_value"].sum(),
        "visits": g["basket_id"].nunique(),
        "n_products": g["product_id"].nunique(),
        "n_stores": g["store_id"].nunique(),
        "retail_disc": g["retail_disc"].sum(),
        "coupon_lines": g["coupon_disc"].apply(lambda s: (s > 0).sum()),
        "private_spend": w[w["brand"] == "Private"].groupby("household_id")["sales_value"].sum(),
        "last_date": g["date"].max(),
        "active_weeks": w.assign(wk=(w["date"] - start).dt.days // 7)
                         .groupby("household_id")["wk"].nunique(),
    }).fillna({"private_spend": 0})

    out = pd.DataFrame(index=prof.index)
    out["spend_per_week"] = prof["spend"] / n_weeks
    out["visits_per_week"] = prof["visits"] / n_weeks
    out["avg_basket"] = prof["spend"] / prof["visits"]
    out["n_products"] = prof["n_products"]
    out["n_stores"] = prof["n_stores"]
    out["active_weeks_share"] = prof["active_weeks"] / np.ceil(n_weeks)
    out["recency_days"] = (end - prof["last_date"]).dt.days
    out["discount_share"] = prof["retail_disc"] / (prof["spend"] + prof["retail_disc"])
    out["coupon_lines_per_week"] = prof["coupon_lines"] / n_weeks
    out["private_label_share"] = prof["private_spend"] / prof["spend"]

    dept = w.pivot_table(index="household_id", columns="dept_group",
                         values="sales_value", aggfunc="sum", fill_value=0)
    dept = dept.div(dept.sum(axis=1), axis=0)
    dept.columns = [f"share_{c}" for c in dept.columns]
    out = out.join(dept.reindex(columns=DEPT_COLS, fill_value=0))
    return out.replace([np.inf, -np.inf], np.nan).fillna(0)


def campaign_table(tables, window_weeks=8, min_start="2017-03-01"):
    """One row per (household, campaign) the household received.

    Features only use what happened BEFORE the campaign started:
    the household's shopping in the previous `window_weeks` weeks,
    how much of that spend was already on products covered by the
    campaign's coupons, and its history with earlier campaigns.
    Target: 1 if the household redeemed at least one coupon of that campaign.
    """
    tr = tables["transactions"]
    camp = tables["campaigns"].merge(tables["campaign_descriptions"], on="campaign_id")
    camp = camp[camp["start_date"] >= pd.Timestamp(min_start)]
    red = tables["coupon_redemptions"]
    cpn = tables["coupons"]

    camp_info = cpn.groupby("campaign_id").agg(
        n_coupons=("coupon_upc", "nunique"), n_coupon_products=("product_id", "nunique"))

    rows = []
    for cid, grp in camp.groupby("campaign_id"):
        start = grp["start_date"].iloc[0]
        end_ = grp["end_date"].iloc[0]
        w_start = start - pd.Timedelta(weeks=window_weeks)
        prof = household_profile(tr, w_start, start)

        # spend already going to products that this campaign's coupons cover
        w = tr[(tr["date"] >= w_start) & (tr["date"] < start)]
        cprods = cpn.loc[cpn["campaign_id"] == cid, "product_id"].unique()
        on_cpn = w[w["product_id"].isin(cprods)].groupby("household_id")["sales_value"].sum()
        tot = w.groupby("household_id")["sales_value"].sum()

        # earlier campaigns: received and redeemed before this one started
        earlier = tables["campaigns"].merge(tables["campaign_descriptions"], on="campaign_id")
        earlier = earlier[earlier["end_date"] < start]
        red_before = red[red["redemption_date"] < start]

        df = grp[["household_id", "campaign_id", "campaign_type", "start_date"]].copy()
        df["duration_days"] = (end_ - start).days
        df = df.merge(prof, left_on="household_id", right_index=True, how="left")
        df["coupon_product_share"] = df["household_id"].map(on_cpn / tot).fillna(0)
        df["past_campaigns"] = df["household_id"].map(
            earlier.groupby("household_id").size()).fillna(0)
        df["past_redemptions"] = df["household_id"].map(
            red_before.groupby("household_id")["coupon_upc"].nunique()).fillna(0)
        rows.append(df)

    data = pd.concat(rows, ignore_index=True)
    data = data.join(camp_info, on="campaign_id")
    for t in ["A", "B", "C"]:
        data[f"type_{t}"] = (data["campaign_type"] == f"Type {t}").astype(int)

    redeemed = red[["household_id", "campaign_id"]].drop_duplicates().assign(redeemed=1)
    data = data.merge(redeemed, on=["household_id", "campaign_id"], how="left")
    data["redeemed"] = data["redeemed"].fillna(0).astype(int)
    # households with no purchases in the window get zeros (they did not shop)
    feat = [c for c in data.columns if c not in
            ["household_id", "campaign_id", "campaign_type", "start_date", "redeemed"]]
    data[feat] = data[feat].fillna(0)
    data.loc[data["visits_per_week"] == 0, "recency_days"] = window_weeks * 7
    return data
