<div align="center">

<img src="assets/amdor_logo.png" alt="AMDOR Analytics" width="230">

# TrustBank: Predicting Who Will Subscribe to a Term Deposit

### Choosing which customers to phone before the campaign starts, so call time goes where it pays

![Python](https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Classification](https://img.shields.io/badge/Task-Classification-63A537?style=for-the-badge)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Run%20all-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

**AMDOR Analytics Data Science Capstone &nbsp;·&nbsp; Project 2**

[**Question**](#the-question) &nbsp;•&nbsp; [**Key results**](#key-results) &nbsp;•&nbsp; [**Evidence**](#the-evidence) &nbsp;•&nbsp; [**Method**](#method) &nbsp;•&nbsp; [**Recommendations**](#recommendations) &nbsp;•&nbsp; [**Limits**](#limits)

</div>

## The question

TrustBank sells term deposits by telephone. Most calls end in a refusal, and every call costs staff time and annoys the customer who did not want it.

**Which customers are most likely to subscribe, using only what the bank knows before it picks up the phone?**

## Key results

| Question | Answer |
|---|---|
| What data? | UCI Bank Marketing dataset (Moro et al., 2014): 45,211 phone contacts from a Portuguese bank, 16 input variables, May 2008 to November 2010. |
| How common is a yes? | **11.7%** of contacts subscribed, so the classes are heavily imbalanced and accuracy alone is misleading. |
| What was left out? | **Call duration.** It is only known after the call, so a model using it cannot be used to build a calling list. |
| How was it tested? | 80/20 stratified split. The test set has 9,043 customers, 1,058 of whom subscribed. |
| Best model | **Random forest** (max depth 12, balanced class weights), chosen on F1-score. |
| How accurate? | Precision **35.9%**, recall **56.5%**, F1 **43.9%** for subscribers. |
| In plain terms | Calling the 1,666 customers the model flagged (18% of the test set) reaches 598 of the 1,058 subscribers. A call to a flagged customer succeeds about 36% of the time, against 11.7% for a random call. |
| Biggest signal | Whether the customer was reached on a known channel. Customers with an unknown contact method subscribe at 4.07%, against 14.92% on mobile. |

### Model comparison (test set, subscribers)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| A. Logistic regression (balanced) | 26.65% | 62.95% | 37.45% |
| B. Decision tree (depth 6, balanced) | 31.28% | 56.24% | 40.20% |
| **C. Random forest (depth 12, balanced)** | **35.89%** | **56.52%** | **43.91%** |
| C with call duration (not usable) | 43.83% | 81.85% | 57.09% |

The last row shows why duration was dropped. It lifts recall from 56.5% to 81.9%, but only because the call has already happened.

## The evidence

**Only about one customer in nine says yes,** so a model that always predicts "no" would look 88% accurate and be useless.

<div align="center">
<img src="assets/01_class_balance.png" alt="Class balance of subscribers and non-subscribers" width="420">
</div>

**Who subscribes depends on occupation, history and timing.** Students (28.7%) and retired customers (22.8%) subscribe most. Blue-collar workers (7.3%) and entrepreneurs (8.3%) subscribe least. A previous successful campaign is the strongest single signal.

<div align="center">
<img src="assets/02_eda_dashboard.png" alt="Subscription rate by occupation, previous outcome, age and month" width="760">
</div>

**Debt and contact channel matter.** Customers without a housing loan subscribe at 16.70% against 7.70% with one. Personal loan holders subscribe at 6.68%. An unknown contact method falls to 4.07%.

<div align="center">
<img src="assets/03_loans_and_contact.png" alt="Subscription rate by housing loan, personal loan and contact method" width="760">
</div>

**Past success predicts future success, and repeated calls wear it down.** Of 1,511 customers who subscribed in an earlier campaign, 64.73% subscribed again. Within one campaign, success drops from 14.60% on the first contact to 5.81% at six or more.

<div align="center">
<img src="assets/04_previous_outcome_and_contacts.png" alt="Subscription rate by previous outcome and by number of contacts" width="760">
</div>

**What the model does with a customer list.** On the 9,043-customer test set, the forest finds 598 subscribers, calls 1,068 who decline, misses 460, and correctly leaves 6,917 uncalled.

<div align="center">
<img src="assets/05_confusion_matrix_random_forest.png" alt="Random forest confusion matrix" width="460">
</div>

**What the model relies on.** Contact method is first (0.103), then age (0.083) and balance (0.082), whether the customer has any loan (0.070), and previous campaign success (0.070 and 0.065).

<div align="center">
<img src="assets/06_feature_importance.png" alt="Top 15 random forest feature importances" width="680">
</div>

## Method

```mermaid
flowchart LR
    A[45,211 contacts] --> B[Clean and explore]
    B --> C[Hypothesis tests: chi-square, Mann-Whitney]
    C --> D[Features: loan flag, contacted before, previous success]
    D --> E[Drop call duration, scale numbers on training data only]
    E --> F[Stratified 80/20 split]
    F --> G[Logistic regression, decision tree, random forest]
    G --> H[Pick on F1, read confusion matrix and importances]
```

1. **Explore** subscription rates by occupation, loans, contact method, month and campaign history.
2. **Test the patterns** with chi-square and Mann-Whitney tests. Previous outcome and subscription are strongly associated (p < 0.001).
3. **Prevent leakage** by excluding call duration.
4. **Engineer features.** `has_any_loan`, `was_contacted_previously` and `prev_campaign_success`.
5. **Scale** continuous variables, fitting the scaler on the training split only.
6. **Compare three models** with class weights to handle the imbalance, and pick the random forest on F1.

## Recommendations

1. **Call returning successes first.** Customers who subscribed before re-subscribe about two times in three. Route them to senior agents at the start of every campaign.
2. **Cap calls at two per customer per campaign.** Returns fall steadily with each extra call, to 5.81% at six or more. Move the time to fresh leads.
3. **Favour customers without loans.** Those without a housing loan subscribe at more than twice the rate. Rank the calling list by model score rather than by month alone.
4. **Fix missing contact details.** An unknown contact method signals very low response. Collect a valid mobile number before calling.
5. **Treat the model as a ranking tool.** Work down the list from the highest score and stop when the cost of a call no longer justifies the expected return.

## Run it

1. Open `TrustBank_Marketing_Capstone_Project_2.ipynb` in Google Colab or Jupyter.
2. The notebook downloads the data with `ucimlrepo` (dataset id 222). An offline copy, `data/bank-full.csv`, is included.
3. Run all cells.

## Files

| File | Purpose |
|---|---|
| `TrustBank_Marketing_Capstone_Project_2.ipynb` | Full notebook with code, outputs and written decisions |
| `TrustBank_Marketing_Report_Amdor_Analytics.pdf` | Written report |
| `Predicting-Bank-Marketing-Success-for-TrustBank.pptx` | Presentation slides |
| `data/` | UCI Bank Marketing files (`bank-full.csv`, `bank-names.txt`) |
| `assets/` | Charts used in this README and the logo |

## Limits

- **Precision is modest.** About two in three calls to flagged customers still fail, and the model misses 43% of subscribers.
- **Some monthly rates rest on few calls.** March, September, October and December show subscription rates of 44% to 52%, but together they hold only 2,008 of 45,211 contacts (477, 579, 738 and 214). Those customers were probably contacted selectively, so concentrating a campaign in those months may not reproduce the rates. May has the most contacts (13,766) and the lowest rate (6.72%).
- **Association, not cause.** Customers with no loan or a past success may subscribe for other reasons, and the data cannot show that changing the call plan would change the outcome.
- **Old data.** Calls were made between 2008 and 2010, during the financial crisis, at one Portuguese bank. Customer behaviour and channels have changed.
- **Features that look useful may not be.** `day` (day of month) ranks highly in the forest but has no obvious business meaning.
- Class weights trade precision for recall. A different threshold would suit a different call budget.

## References

- Moro, S., Rita, P., & Cortez, P. (2014). *Bank marketing* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
- Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22 to 31.
- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5 to 32.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825 to 2830.

## Author

**Ogheneughwe Godwin AKISE**, Data Scientist, AMDOR Analytics capstone

[LinkedIn](https://www.linkedin.com/in/ogheneughwe-akise) · [GitHub](https://github.com/Ogheneughwe) · [X](https://x.com/ogheneughwe)
