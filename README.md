<img src="web/logo.svg" width="56" alt="">

# ClaimGuard

Finding fraudulent healthcare providers in 558,211 insurance claims, and finding out why an earlier model looked too good.

**[Open the demo](https://sushan-adhikari.github.io/claimguard/)**

![A grid of held-out providers, with the ones worth checking first highlighted](screenshot.png)

## How to use it

1. **Audit.** Drag the slider to the number of providers you can check. The squares in front are the ones you would check, and red squares are fraud. The sentence above the grid says how much of the fraud you caught.
2. Switch **Check first** between the model, the biggest bills and a random order, and compare the three.
3. **One provider.** Select a square to load that provider, then change any of its numbers. The score is computed again in your browser, with the reasons under it.
4. **The 100% mistake** explains the data leak described below.
5. **[How it works](https://sushan-adhikari.github.io/claimguard/how.html)** shows the whole way from claims to score: the data, the math, a provider you can follow through each of the 400 trees, training, limits and what I would do next.

To open it on your own machine: `git clone https://github.com/Sushan-Adhikari/claimguard && cd claimguard && make serve`, then visit http://localhost:8013. It needs only Python 3, because the trained model is already in `web/`.

## What I found

**1. The high accuracy was a data leak.** Our 2024 semester report gave a claim-level random forest 94% accuracy. The original notebook and model files are lost, so I rebuilt the setup from the report. The fraud label belongs to the provider, and when claims are shuffled before splitting, 99.95% of test claims come from a provider that is also in the training set.

| Claim-level accuracy (5-fold) | Claims shuffled | Providers kept apart |
|---|---|---|
| Always "not fraud" | 61.9% | 62.1% |
| Logistic regression | 87.3% | 86.5% |
| Decision tree | 100.0% | 84.6% |
| Random forest | 100.0% | 86.5% |

**2. A one-line rule is as good as the models.** Predicting once per provider, on 1,082 providers never used for training or model choice:

| Ranking | Average precision (95% CI) | Fraud found by checking 5% |
|---|---|---|
| Largest total paid first | 0.727 (0.64 to 0.80) | 41% |
| Logistic regression | 0.677 (0.57 to 0.77) | 41% |
| Random forest | 0.722 (0.63 to 0.80) | 45% |
| Gradient boosting | 0.716 (0.62 to 0.80) | 43% |

The interval for random forest minus the rule is -0.036 to 0.027, so this data does not show that the model is better. The likely reason is that the label mostly follows how much a provider bills.

## Method

```mermaid
flowchart LR
  claims[558,211 claims] --> clean[Clean] --> rows["5,410 providers<br>18 numbers each"]
  rows --> train["4,328 to learn from<br>5 x 5 cross-validation"] --> forest["Random forest<br>400 trees"]
  rows --> held["1,082 set aside"] --> test[One final test]
  forest --> test
  forest --> web[Runs in the browser]
```

- A stratified fifth of the providers was set aside and scored once. The rest was used for 5 times repeated 5-fold cross-validation.
- The selection rule was fixed in the code before running: take the simplest model within one standard error of the best. That picked the random forest.
- Intervals are bootstraps over providers (2,000 resamples, paired for comparisons).
- The web app runs the exported 400-tree forest in JavaScript. A test checks that it gives the scikit-learn score for every held-out provider.
- "What moved the score" credits each change along a tree's path to the feature it split on. It describes this model and does not show cause.

## Reproduce it

```bash
make setup reproduce check test    # Python 3.12, Node 20 or newer
```

This downloads the data (108 MB, checked by SHA-256), recomputes everything with fixed seeds, and fails if any score moves by more than 0.01 or any count by more than 2 providers. Between my Mac and GitHub's Linux machine one provider changes sides at the 5% cut-off (46 found instead of 45). The [Reproduce workflow](https://github.com/Sushan-Adhikari/claimguard/actions/workflows/reproduce.yml) does the same on a clean GitHub machine.

## Limits

- Labels mean "potentially fraudulent" in a public teaching dataset, not proven fraud. Nobody documents how they were assigned.
- The data is US Medicare from 2009. Nothing here says how a model would do in Nepal, which was the original project's goal.
- Do not use this to judge a real provider.

## Data and credits

Data: the "Healthcare Provider Fraud Detection Analysis" set, from the [Hugging Face copy](https://huggingface.co/datasets/hwolff/healthcare-provider-fraud). `data/providers.csv` holds totals per anonymous provider made from it.

The 2024 project was by Sushan Adhikari, Prabesh Guragain, Darshan Lamichhane and Samman Pathak at Kathmandu University, supervised by Dr. Rabindra Bista. Sushan wrote this version in December 2026.
