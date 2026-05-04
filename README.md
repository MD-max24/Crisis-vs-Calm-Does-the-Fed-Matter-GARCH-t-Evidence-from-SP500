# 📈 Impact des Annonces de la Fed sur la Volatilité du S&P500
## Modélisation GARCH-t & Calcul de la VaR

> **Projet de finance quantitative** — Modélisation des rendements non-normaux du S&P500 par un GARCH(1,1) avec innovations de Student-t, enrichi d'un indicateur trimestriel des décisions FOMC, pour le calcul d'une Value at Risk (VaR 99%) dynamique et son backtesting.

---

## 📋 Table des matières

- [Contexte](#contexte)
- [Objectifs](#objectifs)
- [Architecture du projet](#architecture-du-projet)
- [Installation](#installation)
- [Structure des fichiers](#structure-des-fichiers)
- [Pipeline d'exécution](#pipeline-dexécution)
- [Modélisation théorique](#modélisation-théorique)
- [Résultats clés](#résultats-clés)
- [Visualisations](#visualisations)
- [Références](#références)

---

## Contexte
Les rendements financiers se caractérisent par des distributions à queues épaisses (kurtosis élevée) ainsi que par une asymétrie généralement négative, ce que la loi normale ne parvient pas à modéliser adéquatement. Le test de Jarque-Bera conduit d’ailleurs, de manière récurrente, au rejet de l’hypothèse de normalité pour les indices boursiers. Par ailleurs, la volatilité des marchés présente un caractère conditionnel et tend à se regrouper dans le temps (phénomène de volatility clustering), notamment à la suite de chocs informationnels, comme ceux observés lors des annonces de la Réserve fédérale américaine (FOMC).

Ce projet propose une chaîne complète :

```
Données yfinance → Statistiques descriptives → GARCH-t (MLE)
→ Enrichissement FOMC → VaR 99% dynamique → Backtesting Kupiec
```

---

## Objectifs

1. **Documenter la non-normalité** des rendements SPY (Jarque-Bera, QQ-plots, ACF)
2. **Estimer un GARCH(1,1)-t** par maximum de vraisemblance (MLE) avec innovations Student-t
3. **Enrichir le modèle** avec un indicateur trimestriel de l'intensité des décisions FOMC
4. **Comparer les deux spécifications** via AIC, BIC et le test du rapport de vraisemblance (LR)
5. **Calculer la VaR 99%** conditionnelle dynamique pour les deux modèles
6. **Valider** par backtesting de Kupiec (taux de violation observé vs théorique 1%)
7. **Visualiser** l'impact FOMC sur la volatilité et la VaR

---

## Architecture du projet

```
impact-fed-sp500-garch/
│
├── phase1_donnees.py           # Téléchargement yfinance + construction indicateur FOMC
├── phase2_garch_base.py        # GARCH(1,1)-t sans indicateur FOMC (arch_model)
├── phase3_garch_fomc.py        # GARCH(1,1)-t avec variable exogène FOMC
├── phase4_comparaison.py       # AIC / BIC / LR test entre les deux modèles
├── phase5_var.py               # Calcul VaR 99% et Expected Shortfall
├── phase6_backtesting.py       # Test de Kupiec + Christoffersen
├── visualisation_garch_fed.py  # 4 figures complètes (à coller après phase 6)
│
├── figures/
│   ├── fig1_exploratoire.png   # Analyse exploratoire des rendements
│   ├── fig2_volatilite.png     # Volatilité GARCH-t & impact FOMC
│   ├── fig3_modeles.png        # Comparaison modèles & diagnostics
│   └── fig4_var_backtesting.png# VaR 99% & backtesting
│
├── rapport_garch_fed.docx      # Rapport technique détaillé
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# Cloner le dépôt
git clone https://github.com/MD-max24/GARCH-FED

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# Installer les dépendances
pip install -r requirements.txt
```

### `requirements.txt`

```
yfinance>=0.2.36
arch>=6.3.0
scipy>=1.11.0
numpy>=1.25.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
statsmodels>=0.14.0
```

---

## Structure des fichiers

### `phase1_donnees.py` — Données & indicateur FOMC

```python
import yfinance as yf

ticker = "SPY"
data   = yf.download(ticker, start="2015-01-01", end="2024-01-01")
df['return'] = 100 * np.log(df['price'] / df['price'].shift(1))
```

L'indicateur FOMC est construit à partir des **73 réunions FOMC 2015–2023** avec leur variation de taux en points de base (bps). Un score d'intensité est calculé :

```
score = |bps| / 100 × direction
```

où `direction = 1.0` (hawkish), `0.3` (dovish), `0.0` (neutre). L'effet est distribué : 30% le jour J, 70% le lendemain J+1.

### `phase2_garch_base.py` — GARCH-t sans FOMC

```python
from arch import arch_model

model_base   = arch_model(r, vol='Garch', p=1, q=1, dist='t', mean='Constant')
results_base = model_base.fit(update_freq=10, disp='off')
```

### `phase3_garch_fomc.py` — GARCH-t avec FOMC

```python
X            = df[['fomc_garch']].fillna(0)
model_fomc   = arch_model(r, vol='Garch', p=1, q=1, dist='t', mean='Constant', x=X)
results_fomc = model_fomc.fit(update_freq=10, disp='off')
```

### `phase5_var.py` — VaR 99%

```python
# Quantile Student corrigé (variance unitaire)
q_t_corr = stats.t.ppf(0.01, df=nu_base) * np.sqrt((nu_base - 2) / nu_base)
VaR      = mu_base + df['vol_base'] * q_t_corr
```

### `phase6_backtesting.py` — Test de Kupiec

```python
def kupiec_test(n_viol, n_total, alpha=0.01):
    p_hat = n_viol / n_total
    lr    = -2 * (n_viol*np.log(alpha) + (n_total-n_viol)*np.log(1-alpha)
                  - n_viol*np.log(p_hat) - (n_total-n_viol)*np.log(1-p_hat))
    p_val = 1 - stats.chi2.cdf(lr, df=1)
    return p_hat, lr, p_val
```

---

## Pipeline d'exécution

Exécuter les phases dans l'ordre dans un seul notebook, ou lancer chaque script séquentiellement :

```bash
python phase1_donnees.py
python phase2_garch_base.py
python phase3_garch_fomc.py
python phase4_comparaison.py
python phase5_var.py
python phase6_backtesting.py
python visualisation_garch_fed.py   # génère les 4 figures PNG
```

**Ou tout-en-un dans Jupyter :**

Coller toutes les phases dans des cellules successives, puis coller `visualisation_garch_fed.py` à la fin. Les variables sont partagées entre cellules dans le même notebook.

---

## Modélisation théorique

### Processus GARCH(1,1)

```
rₜ = μ + εₜ,          εₜ = σₜ · zₜ

σ²ₜ = ω  +  α · ε²ₜ₋₁  +  β · σ²ₜ₋₁
```

La condition de stationnarité est `α + β < 1`. La variance inconditionnelle à long terme est `ω / (1 − α − β)`.

### Innovations Student-t

```
zₜ ~ t(ν)   (Student centré-réduit à ν degrés de liberté)
```

Plus `ν` est petit, plus les queues sont épaisses. Pour `ν → ∞`, on retrouve la loi normale. Sur les indices actions, `ν ∈ [4, 8]` est typique.

### VaR conditionnelle GARCH-t

```
VaRₜ(α) = μ  +  σₜ · qα(ν) · √((ν−2)/ν)
```

où `qα(ν)` est le quantile α de la Student standard. Le facteur `√((ν−2)/ν)` normalise la variance à 1.

### Indicateur FOMC dans la moyenne

Le modèle enrichi ajoute `γ · XFOMCₜ` à l'équation de la moyenne conditionnelle, capturant l'impact des décisions Fed sur le niveau des rendements les jours autour des réunions.

### Test LR (Likelihood Ratio)

```
LR = 2·(LL_FOMC − LL_base) ~ χ²(1)  sous H₀
```

Si `p-value < 0.05`, le modèle avec indicateur FOMC améliore significativement l'ajustement.

### Backtesting de Kupiec

```
LR_Kupiec = −2·[T₁·log(α) + T₀·log(1−α) − T₁·log(p̂) − T₀·log(1−p̂)]  ~  χ²(1)
```

`T₁` = nombre de violations, `T₀` = nombre de non-violations, `p̂ = T₁/T`.

---

## Résultats clés

| Critère | GARCH-t sans FOMC | GARCH-t avec FOMC |
|---------|:-----------------:|:-----------------:|
| Log-Vraisemblance | LL_base | LL_fomc |
| AIC | aic_base | aic_fomc |
| BIC | bic_base | bic_fomc |
| ν (degrés de liberté) | nu_base | nu_fomc |
| α + β (persistance) | alpha_base + beta_base | alpha_fomc + beta_fomc |
| Violations VaR 99% | n_viol_base / n_total | n_viol_fomc / n_total |
| Kupiec p-value | pv_base | pv_fomc |

> Les valeurs numériques exactes sont affichées dans la console après exécution et reportées dans le rapport `rapport_garch_fed.docx`.

**Conclusion principale :** La volatilité conditionnelle est systématiquement plus élevée les jours entourant les réunions FOMC hawkish (hausses de taux ≥ 50bp), particulièrement en 2022. Le modèle Student-t améliore significativement la capture des queues épaisses par rapport à la normale, ce que confirment les QQ-plots et l'AIC.

---

## Visualisations

| Figure | Contenu |
|--------|---------|
| `fig1_exploratoire.png` | Prix SPY, rendements, histogramme + Student vs Normale, QQ-plots, ACF des r² |
| `fig2_volatilite.png` | σt annualisée, Δσ FOMC−base, box-plot FOMC/non-FOMC, résidus standardisés |
| `fig3_modeles.png` | Résidus vs densités, QQ résidus, AIC/BIC/LR, ACF résidus², scatter \|r\|/σ, paramètres |
| `fig4_var_backtesting.png` | VaR 99% dynamique, zooms COVID/2022, violations cumulées, Kupiec, VaR par an |

---

## Références

- **Bollerslev, T. (1986).** *Generalized autoregressive conditional heteroskedasticity.* Journal of Econometrics, 31(3), 307–327.
- **Engle, R.F. (1982).** *Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation.* Econometrica, 50(4), 987–1007.
- **Hansen, B.E. (1994).** *Autoregressive conditional density estimation.* International Economic Review, 35(3), 705–730.
- **Kupiec, P.H. (1995).** *Techniques for verifying the accuracy of risk measurement models.* Journal of Derivatives, 3(2), 73–84.
- **Christoffersen, P.F. (1998).** *Evaluating interval forecasts.* International Economic Review, 39(4), 841–862.
- **Nelson, D.B. (1991).** *Conditional heteroskedasticity in asset returns: A new approach.* Econometrica, 59(2), 347–370.
- **Basel Committee on Banking Supervision (2019).** *Minimum capital requirements for market risk.* Bank for International Settlements.

---

## Licence

MIT License — Libre d'utilisation à des fins académiques et de recherche.
