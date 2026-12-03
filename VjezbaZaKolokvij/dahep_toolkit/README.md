# dahep_toolkit

Modularne funkcije za ispit. Svaka datoteka je samostalna, kopiraj samo sto trebas.

| Datoteka | Sadrzaj |
|---|---|
| distributions.py | Gauss PDF/CDF (erf, numericki), vjerojatnosti (sf, cdf, raspon, neovisni), crtanje |
| montecarlo.py | accept-reject, inverzija (tablica, bisekcija), usporedba ucinkovitosti |
| fitting.py | chi2 fit (curve_fit), chi2 skeniranje (chi2_min+1), MLE, iminuit, propagacija |
| rootio.py | uproot/awkward: grane, invarijantna masa, histogrami |
| CitanjeTXT.py | citanje .txt (jedan stupac, vise stupaca, pandas tablica, redak po redak), pregled, histogram |
| demo.py | pokrece sve primjere (python demo.py) |

Pokretanje: `conda activate cms`, `cd` u mapu, `python demo.py`.

Ideje za ispit:
- P(X>a) = sf, P(X<b) = cdf, P(a<X<b) = cdf(b)-cdf(a), neovisni dogadaji = umnozak.
- Accept-reject: y_max >= max(pdf); ucinkovitost = povrsina pod pdf / povrsina pravokutnika.
- Inverzija: u ~ U[0,1], rijesi CDF(x)=u.
- chi2 fit: sigma= i absolute_sigma=True; chi2/ndf ~ 1 je dobar fit; nesigurnost = pozicija chi2_min+1.
