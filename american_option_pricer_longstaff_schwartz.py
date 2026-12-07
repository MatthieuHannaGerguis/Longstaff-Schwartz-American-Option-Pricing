"""
Projet Pricing ING4, énoncé 1, valorisation d'une option américaine par Longstaff-Schwartz

Pour faire nos choix, on s'est beaucoup appuyé sur le cours Pricing Monte Carlo, sur l'article de
Longstaff et Schwartz (2001) et sur le document sur la méthode LSM de N. Haqueberge. À chaque étape on a
comparé les méthodes possibles, par exemple box-muller plutôt que la transformée inverse, le schéma exact
du MBG plutôt qu'euler, ou de simples puissances plutôt que les polynômes de laguerre.
Ces choix sont expliqués en une ligne dans le code et repris dans le rapport.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


# on aurait pu utiliser np.random directement mais le sujet impose un générateur vu en cours, donc on a repris celui du TD avec les paramètres de Lewis, Goodman et Miller (slide 12)
def genLinCong(x0, N, a=16807, m=2**31 - 1, c=0):
    U = np.empty(N)
    x = x0
    for i in range(N):
        x = (a * x + c) % m
        U[i] = x / m
    return U


# box-muller plutôt que la transformée inverse, comme ça pas besoin d'approcher l'inverse de la loi normale (slides 22 et 24)
def boxMuller(U):
    R = -2 * np.log(U[0::2])
    V = 2 * np.pi * U[1::2]
    Z = np.empty(len(U))
    Z[0::2] = np.sqrt(R) * np.cos(V)
    Z[1::2] = np.sqrt(R) * np.sin(V)
    return Z


# schéma exact du MBG (slide 35), donc pas d'erreur de discrétisation comme avec euler
def simulTrajectoires(S0, sigma, r, q, T, nbPas, nbSimul, seed):
    n = nbSimul * nbPas
    Z = boxMuller(genLinCong(seed, n + n % 2))[:n].reshape(nbSimul, nbPas)
    dt = T / nbPas
    logS = np.cumsum((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z, axis=1)
    return np.hstack([np.full((nbSimul, 1), S0), S0 * np.exp(logS)])


# oMult vaut 1 pour un call et -1 pour un put (slides 43 et 44)
def blackScholes(S0, K, sigma, r, q, T, oMult):
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return oMult * (S0 * np.exp(-q * T) * norm.cdf(oMult * d1) - K * np.exp(-r * T) * norm.cdf(oMult * d2))


#variance estimée avec M - 1 comme sur la slide 49
def resultatMC(flux, niveau=0.95):
    prix = flux.mean()
    marge = norm.ppf(1 - (1 - niveau) / 2) * flux.std(ddof=1) / np.sqrt(len(flux))
    return prix, prix - marge, prix + marge


def longstaffSchwartz(S, K, r, dt, oMult, degre, itmSeulement):
    flux = np.maximum(oMult * (S[:, -1] - K), 0)
    # on s'arrête à t1 car en 0 on vient d'acheter l'option, l'exercer tout de suite n'a pas de sens (document LSM p.18)
    for t in range(S.shape[1] - 2, 0, -1):
        flux = flux * np.exp(-r * dt)
        payoff = np.maximum(oMult * (S[:, t] - K), 0)
        dansMonnaie = payoff > 0
        regression = dansMonnaie if itmSeulement else np.full(len(flux), True)
        if regression.sum() > degre:
            # on régresse les flux réellement obtenus et pas les valeurs estimées, sinon le prix est biaisé vers le haut (article p.118)
            # de simples puissances de S/K au lieu des polynômes de laguerre, l'article précise que ça marche aussi bien (p.123)
            coef = np.polyfit(S[regression, t] / K, flux[regression], degre)
            continuation = np.polyval(coef, S[:, t] / K)
            exercice = dansMonnaie & (payoff > continuation)
            flux[exercice] = payoff[exercice]
    return flux * np.exp(-r * dt)


def pricerAmericain(S0, K, sigma, r, q, T, typeOption="put", degre=3, itmSeulement=True,
                    nbSimul=100000, datesParAn=50, seed=1):
    """
    typeOption "call" ou "put", sigma, r et q en décimal (0.2 pour 20 %), T en années.
    itmSeulement=True pour ne régresser que sur les trajectoires dans la monnaie.
    50 dates d'exercice par an et degré 3 par défaut, comme dans l'article, pour pouvoir comparer à sa table 1.
    """
    if typeOption not in ("call", "put"):
        raise ValueError("typeOption doit valoir 'call' ou 'put'")
    oMult = 1 if typeOption == "call" else -1
    nbPas = max(1, round(datesParAn * T))
    S = simulTrajectoires(S0, sigma, r, q, T, nbPas, nbSimul, seed)
    flux = longstaffSchwartz(S, K, r, T / nbPas, oMult, degre, itmSeulement)
    prix, bas, haut = resultatMC(flux)
    # l'européen est calculé sur les mêmes trajecotires pour que le bruit se compense dans la prime d'exercice anticipé
    europeenMC = np.mean(np.exp(-r * T) * np.maximum(oMult * (S[:, -1] - K), 0))
    return prix, bas, haut, europeenMC


# l'arbre de cox-ross-rubinstein n'était pas demandé, mais on en avait besoin comme prix de réference pour vérifier notre call (l'article ne donne que des puts)
def arbreCRR(S0, K, sigma, r, q, T, oMult, nbPas=2000):
    dt = T / nbPas
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    j = np.arange(nbPas + 1)
    V = np.maximum(oMult * (S0 * u**(nbPas - j) * d**j - K), 0)
    for i in range(nbPas - 1, -1, -1):
        j = np.arange(i + 1)
        S = S0 * u**(i - j) * d**j
        V = np.maximum(oMult * (S - K), np.exp(-r * dt) * (p * V[:-1] + (1 - p) * V[1:]))
    return V[0]


if __name__ == "__main__":

    # on prend l'actif théorique de l'article car ses prix sont publiés (table 1 p.127), ça nous sert de référence
    S0, K, sigma, r, q, T = 40, 40, 0.2, 0.06, 0.0, 1
    degre, itmSeulement, nbSimul = 3, True, 100000

    print("=== 0. Premiers tests ===")
    # l'exemple à 8 trajectoires de l'article (p.115 à 120) : K = 1,10, r = 6 %, 3 dates, degré 2
    S8 = np.array([[1, 1.09, 1.08, 1.34], [1, 1.16, 1.26, 1.54], [1, 1.22, 1.07, 1.03], [1, 0.93, 0.97, 0.92],
                   [1, 1.11, 1.56, 1.52], [1, 0.76, 0.77, 0.90], [1, 0.92, 0.84, 1.01], [1, 0.88, 1.22, 1.34]])
    print(f"Exemple à 8 trajectoires : put américain = {longstaffSchwartz(S8, 1.10, 0.06, 1, -1, 2, True).mean():.4f}"
          f" (article : 0.1144)")
    # notre arbre à 2 pas fait à la main, puis le même arbre à 2 000 pas
    print(f"Arbre CRR à 2 pas (notre brouillon) = {arbreCRR(S0, K, sigma, r, q, T, -1, nbPas=2):.2f} | "
          f"à 2 000 pas = {arbreCRR(S0, K, sigma, r, q, T, -1):.4f}\n")

    print("=== 1. Put américain, table 1 de l'article (K = 40, r = 6 %) ===")
    print(f"{'S0':>3}{'sigma':>7}{'T':>3} |{'prix LS':>9}   {'IC à 95 %':^17} |{'article':>8} |{'arbre CRR':>10}")
    # valeurs de l'article obtenues par différences finies (p.127)
    table1 = [(36, 0.2, 1, 4.478), (36, 0.2, 2, 4.840), (40, 0.2, 1, 2.314),
              (40, 0.4, 1, 5.312), (44, 0.2, 1, 1.110), (44, 0.2, 2, 1.690)]
    for s, v, t, article in table1:
        prix, bas, haut, _ = pricerAmericain(s, K, v, r, q, t, "put", degre, itmSeulement, nbSimul)
        print(f"{s:>3}{v:>7.1f}{t:>3} |{prix:>9.4f}   [{bas:.4f} ; {haut:.4f}] |{article:>8.3f} |"
              f"{arbreCRR(s, K, v, r, q, t, -1):>10.4f}")

    print("\n=== 1 bis. Choix du degré et des trajectoires (put S0 = K = 40, T = 1) ===")
    reference = arbreCRR(S0, K, sigma, r, q, T, -1)
    print(f"Référence arbre CRR = {reference:.4f}")
    for itm in [True, False]:
        for d in [1, 2, 3, 4, 5]:
            debut = time.time()
            prix, bas, haut, _ = pricerAmericain(S0, K, sigma, r, q, T, "put", d, itm, nbSimul)
            print(f"ITM seulement = {itm!s:5s} | degré {d} | prix = {prix:.4f} | "
                  f"écart = {prix - reference:+.4f} | {time.time() - debut:.1f} s")

    print("\n=== 2. Américain contre européen (S0 = 40) ===")
    #prime LS = américain LS - européen MC sur les mêmes trajectoires, prime arbre = arbre CRR - Black-Scholes
    print(f"{'':<4}{'K':>4}{'T':>5}{'q':>6} |{'euro BS':>8}{'euro MC':>8}{'amér LS':>8} |{'prime LS':>9}{'prime arbre':>12}")
    cas = [("put", t, k, q) for t in [0.5, 1, 2] for k in [36, 40, 44]]
    cas += [("call", T, K, div) for div in [0.0, 0.04, 0.08]]
    for typeOption, t, k, div in cas:
        oMult = 1 if typeOption == "call" else -1
        prix, bas, haut, euroMC = pricerAmericain(S0, k, sigma, r, div, t, typeOption, degre, itmSeulement, nbSimul)
        euroBS = blackScholes(S0, k, sigma, r, div, t, oMult)
        arbre = arbreCRR(S0, k, sigma, r, div, t, oMult)
        print(f"{typeOption:<4}{k:>4}{t:>5.1f}{div:>6.2f} |{euroBS:>8.4f}{euroMC:>8.4f}{prix:>8.4f} |"
              f"{prix - euroMC:>+9.4f}{arbre - euroBS:>+12.4f}")

    print("\n=== 3. Impact du nombre de simulations sur l'intervalle de confiance (put S0 = K = 40, T = 1) ===")
    listeN = [1000, 5000, 10000, 50000, 100000, 200000]
    resultats = []
    for n in listeN:
        debut = time.time()
        prix, bas, haut, _ = pricerAmericain(S0, K, sigma, r, q, T, "put", degre, itmSeulement, n)
        resultats.append((prix, bas, haut))
        print(f"N = {n:6d} | prix = {prix:.4f} [{bas:.4f} ; {haut:.4f}] | largeur = {haut - bas:.4f} | "
              f"largeur x racine(N) = {(haut - bas) * np.sqrt(n):.2f} | {time.time() - debut:.1f} s")

    prix, bas, haut = np.array(resultats).T
    plt.figure(figsize=(5, 3.2))
    plt.plot(listeN, prix, "o-", label="prix LS")
    plt.fill_between(listeN, bas, haut, alpha=0.3, label="IC à 95 %")
    plt.axhline(reference, color="black", linestyle="--", label="arbre CRR")
    plt.xscale("log")
    plt.xlabel("nombre de simulations N")
    plt.ylabel("prix du put américain")
    plt.legend()
    plt.savefig("convergence_IC.png", dpi=200, bbox_inches="tight")
    plt.show()
