import numpy as np
from .common import close
NAME = "S15  naive Bayes posterior sums to one"

def run():
    prior = np.array([0.5, 0.5])
    likelihood = np.array([0.8, 0.3])       # P(word | class)
    post = prior * likelihood
    post = post / post.sum()
    assert close(post.sum(), 1.0, tol=1e-12)
    assert close(post[0], 0.8 / 1.1, tol=1e-9)
    assert post[0] > post[1]

    # Lesson 15 table: 100 e-mails, 30 spam, 25 contain "free", 21 of those spam.
    # The table implies P(free | ham) = 4/70, hence evidence 0.25 and posterior 0.84.
    p_spam = 30 / 100
    p_free_given_spam = 21 / 30
    p_free_given_ham = 4 / 70
    evidence_table = p_free_given_spam * p_spam + p_free_given_ham * (1 - p_spam)
    posterior_table = p_free_given_spam * p_spam / evidence_table
    assert close(p_free_given_ham, 4 / 70, tol=1e-12)
    assert close(evidence_table, 0.25, tol=1e-12)
    assert close(posterior_table, 21 / 25, tol=1e-12)
    assert close(posterior_table, 0.84, tol=1e-12)

    # Distinct 5% ham-likelihood scenario: evidence 0.245 and posterior 6/7.
    evidence_five = p_free_given_spam * p_spam + 0.05 * (1 - p_spam)
    posterior_five = p_free_given_spam * p_spam / evidence_five
    assert close(evidence_five, 0.245, tol=1e-12)
    assert close(posterior_five, 6 / 7, tol=1e-12)
    assert close(posterior_five, 0.8571428571428571, tol=1e-12)

    # Natural-log odds: log posterior odds = log likelihood ratio + log prior odds.
    # For the 5% scenario: ln(0.21/0.035) = ln 6 = ln 14 + ln(3/7) = 1.791759...
    log_posterior_odds = np.log(0.21 / 0.035)
    log_likelihood_ratio = np.log(0.7 / 0.05)
    log_prior_odds = np.log(0.3 / 0.7)
    assert close(log_posterior_odds, np.log(6.0), tol=1e-12)
    assert close(log_posterior_odds, log_likelihood_ratio + log_prior_odds, tol=1e-12)
    assert close(log_posterior_odds, 1.791759469228055, tol=1e-9)
    # Logistic regression on the same binary feature: slope = ln LR, intercept = ln prior odds.
    assert close(log_likelihood_ratio, np.log(14.0), tol=1e-12)
    assert close(log_prior_odds, np.log(3.0 / 7.0), tol=1e-12)
    assert close(log_likelihood_ratio + log_prior_odds, np.log(6.0), tol=1e-12)
