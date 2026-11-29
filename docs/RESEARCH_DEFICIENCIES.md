# Research check: deficiency claims (primary sources)

Checked 2026-11-28. Only primary sources are used: the Kaggle dataset's own description, the papers, shap source code, and the NIST CSRC glossary. Local PDFs were read with `pdftotext`. Page numbers are PDF pages. Folder `PAPERS` = `/Users/vikas/Documents/CSE 543 Info Assurance & Security/CSE 543 - Group 6/01 - List Of Papers Studied/`.

| # | Claim | Verdict |
|---|-------|---------|
| 1a | `isFlaggedFraud` = transfer > 200,000 | Confirmed (wording says "transfer", not the TRANSFER type) |
| 1b | Balance columns must not be used because fraud is cancelled | Confirmed |
| 1c | 8,213 fraud / 6,362,620 rows (~0.13%) | Unverifiable from a primary source (not in Kaggle description) |
| 2 | EMSS 2016 paper documents fraud injection / 11-column schema / `isFlaggedFraud` | Refuted (none of the three) |
| 2b | Paper: CASH-IN increases balance | Confirmed |
| 3a | SHAP local accuracy: attributions sum to the one output explained | Confirmed |
| 3b | TreeExplainer supports sklearn IsolationForest | Confirmed, with a scale caveat |
| 3c | Sound way to explain the 0.8/0.2 blend | See section 3 |
| 4 | NIST "audit trail" definition | Confirmed (3 variants) |
| 5 | Kong et al.: 4,170 = 2,502 train / 1,668 test; metrics on test | Confirmed |
| 6 | Hassani 2024: food safety + GDPR DPAs, no banking/fraud | Confirmed |

## 1. Kaggle PaySim1 description

Source: the description text for `ealaxi/paysim1`. The HTML page (https://www.kaggle.com/datasets/ealaxi/paysim1) is rendered by JavaScript and returned only the title. The same author-written text came from Kaggle's public metadata endpoint https://www.kaggle.com/api/v1/datasets/view/ealaxi/paysim1 (field `descriptionNullable`; owner "Edgar Lopez-Rojas", license CC BY-SA 4.0, version 2, lastUpdated 2017-04-03). This is Kaggle's own copy, not a mirror.

**1a. isFlaggedFraud: Confirmed.**
> "isFlaggedFraud - The business model aims to control massive transfers from one account to another and flags illegal attempts. An illegal attempt in this dataset is an attempt to transfer more than 200.000 in a single transaction."

Note: the text uses "200.000" (dot as thousands separator) and the lowercase verb "transfer". It does **not** say the rule applies only to `type == TRANSFER`. If the code or docs claim "TRANSFER > 200,000", check that on the CSV.

**1b. Balance columns: Confirmed.**
> "#NOTE: Transactions which are detected as fraud are cancelled, so for fraud detection these columns (oldbalanceOrg,  newbalanceOrig, oldbalanceDest, newbalanceDest  ) must not be used."

Related text from the same description:
> "oldbalanceDest - initial balance recipient before the transaction. Note that there is not information for customers that start with M (Merchants)."

> "isFraud - This is the transactions made by the fraudulent agents inside the simulation. In this specific dataset the fraudulent behavior of the agents aims to profit by taking control or customers accounts and try to empty the funds by transferring to another account and then cashing out of the system."

> "This synthetic dataset is scaled down 1/4 of the original dataset and it is created just for Kaggle."

> "PaySim uses aggregated data from the private dataset to generate a synthetic dataset that resembles the normal operation of transactions and injects malicious behaviour to later evaluate the performance of fraud detection methods."

**1c. Fraud count/rate: Unverifiable.** The Kaggle description gives no row count, fraud count, or fraud rate. The author's GitHub README (https://raw.githubusercontent.com/EdgarLopezPhD/PaySim/master/README.md) has no counts and no 200,000 rule either. The 6,362,620 / 8,213 figures could only be confirmed by downloading the CSV, which needs a Kaggle login and was not attempted. Run `df.shape` and `df.isFraud.sum()` on first load (as docs/RESEARCH.md already says).

## 2. PaySim EMSS 2016 paper

Source: `PAPERS/21_PaySim_A_Financial_Mobile_Money_Simulator_for_Fraud_Detection.pdf` (7 pp.). Checked against the online copy https://www.msc-les.org/proceedings/emss/2016/EMSS2016_249.pdf: the same quotes are present and none of the column names appear.

**Fraud injection: Refuted. The paper puts it out of scope.** (p.1, abstract/intro)
> "The scope of this paper covers the design and construction of the simulator as well as the evaluation of the quality of the data generated. The injection of malicious fraud behaviour and the application of different fraud detection methods are outside the scope of this paper"

(p.6, conclusions)
> "Future work on the simulator is to add to the model fraudulent agents and run different scenarios to test the efficacy and accuracy of diverse fraud detection methods. We also want to make a synthetic data set available to other researchers"

**11-column schema / isFlaggedFraud: Refuted.** None of `isFlaggedFraud`, `isFraud`, `nameOrig`, `oldbalanceOrg`/`oldbalanceDest` appears anywhere in either copy (grep returned 0 matches). The only dataset table is Table 1 (p.6), which lists TYPE, Count, avgAmount for the 5 transaction types of dataset "PS41840" ("around 23 million records"). Cite the Kaggle description (section 1) for the schema and `isFlaggedFraud`, and the paper only for the simulator design.

**CASH-IN definition: Confirmed.** (p.2)
> "CASH-IN is the process of increasing the balance of account by paying in cash to a merchant."
> "CASH-OUT is the opposite process of CASH-IN, it means to withdraw cash from a merchant which decreases the balance of the account."

## 3. SHAP and the 0.8/0.2 blend

**3a. Local accuracy: Confirmed.** Lundberg & Lee 2017, `PAPERS/17_A Unified Approach to Interpreting Model Predictions.pdf`, p.4:
> "local accuracy requires the explanation model to at least match the output of f for the simplified input x′ (which corresponds to the original input x)."
> "Property 1 (Local accuracy) f(x) = g(x′) = φ0 + Σ_{i=1}^{M} φi x′i" ... "where φ0 = f(hx(0)) represents the model output with all simplified inputs toggled off (i.e. missing)."

Here `f` is the single function being explained, so the attributions add up to that function's output and no other.

shap source (github.com/shap/shap, `shap/explainers/_tree.py`, master at commit 802bf98, 2026-11-10), `model_output` docstring:
> "If "raw", then we explain the raw output of the trees, which varies by model. ... For binary classification in XGBoost, this is the log odds ratio."
> "If "probability", then we explain the output of the model transformed into probability space (note that this means the SHAP values now sum to the probability output of the model)."
> "Currently the "probability" and "log_loss" options are only supported when ``feature_perturbation="interventional"``."

Repo fact: `src/fraudlens/xai/shap_explainer.py` calls `shap.TreeExplainer(detector.clf)` with the default `model_output="raw"`. Its SHAP values therefore sum to the XGBoost **log-odds**. They do not sum to `predict_proba`, and they do not sum to the blended score from `models/detector.py::score()`.

**3b. IsolationForest in TreeExplainer: Confirmed, with a caveat.** `_tree.py` (same commit), `TreeEnsemble.__init__`:
```python
elif safe_isinstance(model, ["sklearn.ensemble.IsolationForest",
                             "sklearn.ensemble._iforest.IsolationForest"]):
    ...
    self.trees = [IsoTree(e.tree_, f, scaling=scaling, ...)
                  for e, f in zip(model.estimators_, model.estimators_features_)]
    self.tree_output = "raw_value"
```
`IsoTree` recomputes each leaf value as `level + _average_path_length(n_node_samples)` and scales by `1/len(estimators_)`. So TreeExplainer explains the **mean path length E[h(x)]**. The repo's `anomaly_score` is `-iso.score_samples(X)`. In sklearn that value equals 2^(-E[h(x)]/c(n)), a nonlinear and decreasing function of the path length, and the repo then min-max scales and clips it. IsoForest SHAP values therefore add up to the path length, not to the anomaly component in the blend. They also have the opposite sign: a shorter path means more anomalous. The formula is from sklearn behaviour and was not re-quoted from sklearn source here.

**3c. Ways to explain s = 0.8·p_xgb + 0.2·a (derived from the sources above).**
1. **Explain each component separately and label it.** Show XGBoost SHAP (state "log-odds" or "probability") and the IsoForest contribution separately, plus the 0.8/0.2 weights. This is simple and honest, but no single set of attributions sums to `s`.
2. **Model-agnostic SHAP on the blend function.** shap `_kernel.py` docstring: "Uses the Kernel SHAP method to explain the output of any function." `model` is "User supplied function that takes a matrix of samples (# samples x # features) and computes the output of the model". Pass `lambda X: detector.score(X)` with a background sample. Local accuracy then holds for `s` itself. The cost is that it is approximate and slower.
3. **Linearity.** Shapley values are linear in the game (the classical Shapley additivity axiom; it is not stated as a numbered property in Lundberg & Lee). So φ(0.8·f1 + 0.2·f2) = 0.8·φ(f1) + 0.2·φ(f2), **only if** both are computed on the **output scale used in the blend**, with the **same background data and perturbation method**. For FraudLens that means XGBoost with `model_output="probability"` (interventional, background data required), not raw log-odds. The anomaly term must also be explained exactly as computed (min-max scaled `-score_samples`). Native IsoTree SHAP explains path length, so that term needs Kernel SHAP or must be left out of the combined attribution.

## 4. NIST "audit trail": Confirmed

Source: https://csrc.nist.gov/glossary/term/audit_trail (fetched 2026-11-28). The page lists three definitions:
> "A chronological record that reconstructs and examines the sequence of activities surrounding or leading to a specific operation, procedure, or event in a security-relevant transaction from inception to result."
Sources: NIST SP 800-37 Rev. 2; NIST SP 800-53 Rev. 5

> "A chronological record that reconstructs and examines the sequence of activities surrounding or leading to a specific operation, procedure, or event in a security relevant transaction from inception to final result."
Sources: CNSSI 4009-2022

> "A chronological record of system activities that is sufficient to enable the reconstruction and examination of the sequence of events and activities surrounding or leading to an operation, procedure, or event in a security-relevant transaction from inception to results."
Sources: NISTIR 7316 under Audit Trail

Recommendation: cite the SP 800-53 Rev. 5 wording.

## 5. Kong et al. (BPPD / DetectorLLM): Confirmed

Source: `PAPERS/12_Separation of Concerns for Privacy-Preserving LLM Adoption- A Banking Architecture Framework.pdf` (Kong, Bartolucci, Caccioli, Destefanis; FinanSE '26; 8 pp.).

Split (p.4):
> "The final dataset contained 4,170 samples split 60:40 into 2,502 training and 1,668 test examples, with stable proportions of safe (24%), unsafe (76%), single-label (41%), and multi-label (35%) prompts across splits."

Evaluated on the test set (p.4): "Evaluation used zero-shot prompting on the 1,668 test samples." Also (p.5): "All models underwent zero-shot evaluation on the identical 1,668-sample test set." Abstract (p.1): "Evaluation on 1,668 test samples demonstrates substantial improvements over baseline: safety classification accuracy increases from 73.6% to 99.9%, multi-label Subset Accuracy improves from 30.5% to 98.5%, and Privacy Hiding Rate rises from 14.4% to 87.3%."

All three metrics are test-set results for **DetectorLLM-LoRA** (p.5): "DetectorLLM-LoRA reaches 99.9% accuracy with F1-score 99.9% and AUPRC 0.999"; "Subset Accuracy 98.5%"; "DetectorLLM-LoRA reaches PHR 87.3%, while DetectorLLM-FreezeFT attains PHR 90.8%". Caveats: Freeze-FT gets 99.3% / 94.0% / 90.8%. The authors say (p.7): "The test split is disjoint from training but originates from the same process, leaving robustness to real-world data untested." The conclusion (p.7) loosely says "producing 4,170 training samples", which contradicts the split, so cite the p.4 sentence.

## 6. Hassani 2024 (RE doctoral paper): Confirmed

Source: `PAPERS/8_Enhancing Legal Compliance and Regulation Analysis with Large Language Models.pdf` (arXiv:2404.17522v1, 5 pp.). Abstract (p.1):
> "This research explores the application of Large Language Models (LLMs) for automating the extraction of requirement-related legal content in the food safety domain and checking legal compliance of regulatory artifacts. With Industry 4.0 revolutionizing the food industry and with the General Data Protection Regulation (GDPR) reshaping privacy policies and data processing agreements..."

p.1: "Our primary focus is on the Safe Food for Canadians Regulations (SFCR)"; p.2: "We use Data Processing Agreements (DPAs), as defined by GDPR, to illustrate ideas and conduct evaluations." "bank", "fraud", "money", "payment" and "credit" appear nowhere in the text. "financ*" appears only three times on p.1, all about cost ("financial resources", "financial constraints", "financial cost"). Use it only as an LLM-for-compliance analogy, not as evidence about banking or fraud.
