# American Option Pricing | Longstaff-Schwartz Monte Carlo

Pricing American options by Monte Carlo simulation with the least-squares method of Longstaff and Schwartz (2001), written from scratch in Python.

**Authors** | Alexis Hanna Gerguis, Matthieu Hanna Gerguis, Lilou-Ann de Heaulme de Boutsocq, Armand Bouquerel, Grégoire Baud, Imane Boussoughi Nahid, Clara Folch, Muriel Kougblenou, Axel Manigandagopal, Abdel Moussa
**Year** | 2026

## Files

| File | Content |
|---|---|
| 💻 [**american_option_pricer_longstaff_schwartz.py**](american_option_pricer_longstaff_schwartz.py) | The full pricer in a single script, with every modelling choice explained in the comments (in French). |
| 📄 [**Report**](Report_Longstaff-Schwartz_American_Option_Pricing.pdf) | Three-page report on how the pricer was built, validated and what the results show (in French). |
| 📈 [**convergence_IC.png**](convergence_IC.png) | Price and 95% confidence interval as the number of simulations grows. |

## How the pricer works

1. **Random numbers.** A linear congruential generator (Lewis, Goodman and Miller parameters) with a fixed seed, so every run gives the same result.
2. **Normal draws.** Box-Muller rather than the inverse transform, which avoids approximating the inverse of the normal distribution.
3. **Price paths.** The exact solution of geometric Brownian motion rather than an Euler scheme, so there is no discretisation error. 100,000 paths and 50 exercise dates per year by default.
4. **Exercise decision.** Going backwards in time, the realised discounted cash flows are regressed on powers of S/K, using in-the-money paths only. The option is exercised when the immediate payoff beats the estimated continuation value.
5. **Result.** One function returns the American price, its 95% confidence interval and the European price computed on the same paths.

A Cox-Ross-Rubinstein binomial tree (2,000 steps) and the Black-Scholes formula are also coded as independent benchmarks.

```python
pricerAmericain(S0, K, sigma, r, q, T, typeOption="put", degre=3, itmSeulement=True, nbSimul=100000)
# returns (price, lower CI bound, upper CI bound, European Monte Carlo price)
```

## Validation

The pricer is checked against Table 1 of the original paper (finite-difference prices, K = 40, r = 6%, q = 0).

| S0 | σ | T | Our price | 95% CI | Paper | CRR tree |
|---|---|---|---|---|---|---|
| 36 | 0.2 | 1 | 4.484 | 4.465 to 4.502 | 4.478 | 4.487 |
| 36 | 0.2 | 2 | 4.845 | 4.823 to 4.866 | 4.840 | 4.848 |
| 40 | 0.2 | 1 | 2.315 | 2.298 to 2.332 | 2.314 | 2.319 |
| 40 | 0.4 | 1 | 5.330 | 5.295 to 5.366 | 5.312 | 5.318 |
| 44 | 0.2 | 1 | 1.114 | 1.102 to 1.127 | 1.110 | 1.113 |
| 44 | 0.2 | 2 | 1.690 | 1.673 to 1.707 | 1.690 | 1.694 |

Every published price falls inside our confidence interval. The script also reproduces the paper's 8-path worked example exactly (0.1144).

The script goes further with the choice of regression degree, the early-exercise premium of American over European options (puts and calls with dividends) and the convergence of the confidence interval, which shrinks as 1/√N.

![Convergence of the price and confidence interval](convergence_IC.png)

## Running the code

```bash
pip install -r requirements.txt
python american_option_pricer_longstaff_schwartz.py
```

The full run takes under a minute and prints every table before saving the convergence chart.

## References

- F. A. Longstaff and E. S. Schwartz (2001), *Valuing American Options by Simulation - A Simple Least-Squares Approach*, The Review of Financial Studies, 14(1), 113-147. [doi.org/10.1093/rfs/14.1.113](https://doi.org/10.1093/rfs/14.1.113)
- N. Haqueberge (2017), *Évaluation de produits dérivés par méthode de Monte-Carlo*, lecture notes on the LSM method.
- A. W. Sanoussi Mani, *Pricing Monte Carlo*, course slides, 2026-2027.
