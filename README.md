# How could Lidl Plus pick *your* coupons?

**Customer segmentation and coupon-redemption prediction with classic machine learning**

Simran Vishnoi and [friend's name]
Machine Learning, MSc Data Science for Management, University of Parma, 2026/27

---

## The idea

When you pay at Lidl and scan the Lidl Plus app, your receipt is saved and you later get coupons that seem made for you. Lidl says it compares your purchases with those of other customers to work out what you might like. We wanted to see how a system like that could work, using only the methods from our Machine Learning course.

Lidl's data is not public, so we used the closest open alternative: **"The Complete Journey"** by 84.51° / dunnhumby. It is one year (2017) of real loyalty-card data from a US supermarket chain: 2,469 households, 1.47 million purchase lines, 27 marketing campaigns, and a record of which coupons each household actually redeemed.

We ask two questions:

1. **What types of shoppers are there?** (clustering)
2. **Before a campaign starts, can we tell which households will use its coupons?** (classification)

and a third, smaller one:

3. **Which few pieces of information about a customer are really needed?** (genetic algorithm)

## Notebooks

Run them in order. Each one saves what the next needs.

| # | Notebook | What it does | Course topics |
|---|---|---|---|
| 01 | [`01_data_and_features`](notebooks/01_data_and_features.ipynb) | loads the data, turns receipts into one profile per household and one row per household x campaign, first exploration | setting up an ML experiment, data quality, class balance |
| 02 | [`02_clustering`](notebooks/02_clustering.ipynb) | groups households into five shopper segments | k-means, choosing k, stability across random seeds |
| 03 | [`03_classification`](notebooks/03_classification.ipynb) | predicts coupon redemption and compares seven methods | kNN, decision trees, bagging, random forest, AdaBoost, MLP, SVM, validation curves, repeated stratified cross-validation, confusion matrix, ROC |
| 04 | [`04_genetic_feature_selection`](notebooks/04_genetic_feature_selection.ipynb) | a genetic algorithm (DEAP) searches for the smallest useful set of features | evolutionary computation, genetic algorithms |

The shared feature code is in [`src/features.py`](src/features.py), so every notebook uses exactly the same definitions.

## Main results

### Five shopper segments

![Segment centroids](figures/02_segment_heatmap.png)

| Segment | Households | Typical behaviour | Coupon redemption rate |
|---|---|---|---|
| Coupon enthusiasts | 144 | highest spend and visits, use coupons far more than anyone | about 37% |
| Big weekly shoppers | 905 | large grocery baskets, few coupons | about 8% |
| Fuel and quick stop | 296 | a quarter of spend on fuel, many short visits, own-brand products | about 9% |
| Light deal-seekers | 742 | low spend, highest share bought on discount | about 5% |
| Occasional household-goods buyers | 382 | rare visits, mostly drugstore and household items | about 4% |

The silhouette score is low for every number of clusters (about 0.11 to 0.13). Real shoppers form a continuum rather than neat groups, so k = 5 was chosen for being easy to interpret and act on.

### Predicting who will use a coupon

Features come only from the 8 weeks **before** each campaign. The model is trained on campaigns that started before September 2017 and tested on the later ones, the way a retailer would use it.

| Model | CV ROC AUC (3 x 10 folds) | Test ROC AUC |
|---|---|---|
| Random forest | 0.814 ± 0.033 | 0.811 |
| AdaBoost | 0.807 ± 0.033 | 0.815 |
| MLP (one hidden layer) | 0.802 ± 0.033 | 0.789 |
| SVM (RBF) | 0.798 ± 0.030 | 0.763 |
| Bagging (trees) | 0.797 ± 0.038 | 0.816 |
| kNN (k = 151) | 0.791 ± 0.032 | 0.781 |
| Decision tree (depth 3) | 0.764 ± 0.036 | 0.793 |

The random forest was chosen on cross-validation (not on the test set). On the test campaigns it finds 61% of the households that redeemed, and **sending coupons only to the top 20% of households it ranks highest reaches 59% of all redeemers**, about three times better than random targeting.

![Cumulative gain](figures/03_gain_curve.png)

The most important signals are past coupon use, coupons redeemed in earlier campaigns, and whether the household already buys the products the coupons are for. A three-level decision tree turns this into rules a marketing team can read, with a test AUC of 0.79.

### Fewer features with a genetic algorithm

A genetic algorithm (DEAP, 3 runs with different seeds) cut the 34 features down to 5 to 7. For kNN, all three small sets did as well as or better than the full set on the test campaigns (AUC 0.78 to 0.80 vs 0.78). The runs chose different but interchangeable features, which taught us to judge a feature set as a whole.

## How to run it

```bash
git clone https://github.com/Simran-2400/lidl-coupons-ml.git
cd lidl-coupons-ml
pip install -r requirements.txt
jupyter notebook notebooks/
```

The first notebook downloads the data automatically through the [`completejourney_py`](https://github.com/cunningjames/completejourney_py) package and stores it in `data/` (not tracked by git). Total run time is about 10 minutes on a laptop, most of it in notebooks 03 and 04.

To use Google Colab instead, open a notebook from GitHub, then run this in the first cell:

```python
!git clone https://github.com/Simran-2400/lidl-coupons-ml.git
%cd lidl-coupons-ml/notebooks
!pip install -q deap completejourney_py
```

## Repository structure

```
lidl-coupons-ml/
├── notebooks/        the four notebooks, run in order
├── src/
│   ├── features.py   loading data and building features
│   └── plotting.py   shared figure style
├── figures/          all figures, saved by the notebooks
├── data/             downloaded data (ignored by git)
├── requirements.txt
└── README.md
```

## Limitations

- The data comes from a US supermarket, not from Lidl, and its coupons belong to marketing campaigns rather than an app. The question is the same, but we don't know how Lidl's own system works.
- Only about 12% of household-campaign pairs end in a redemption, so precision stays modest: most households the model targets still won't redeem.
- Demographics exist for only 801 households, so we left them out of the models.
- Results come from one retailer and one year. A real system would need to be re-checked over time.

## Data source and credits

The Complete Journey dataset by 84.51° / dunnhumby, accessed through `completejourney_py` (data released under CC0). Course material: Prof. Stefano Cagnoni, Machine Learning, University of Parma.
