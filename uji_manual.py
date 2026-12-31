# Kasus uji perhitungan manual: 8 data latih, 2 fitur (energy, acousticness)
import numpy as np
from sklearn.naive_bayes import GaussianNB

acoustic = [(0.292, 0.868), (0.287, 0.810), (0.118, 0.979), (0.855, 0.174)]
edm = [(0.718, 0.00637), (0.303, 0.238), (0.565, 0.396), (0.792, 0.191)]
X = np.array(acoustic + edm)
y = np.array(['acoustic'] * 4 + ['edm'] * 4)
x = np.array([0.430, 0.565])   # I'm Yours

# from scratch (rumus sama dengan program utama)
kelas, skor = ['acoustic', 'edm'], []
for c in kelas:
    d = X[y == c]
    mu, var = d.mean(axis=0), d.var(axis=0)
    lik = np.exp(-(x - mu) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)
    skor.append(np.log(len(d) / len(X)) + np.log(np.maximum(lik, 1e-300)).sum())
p = np.exp(np.array(skor) - max(skor))
p = p / p.sum() * 100

p_sk = GaussianNB().fit(X, y).predict_proba([x])[0] * 100
for i, c in enumerate(kelas):
    print(f"{c:<9} from scratch: {p[i]:.4f}% | scikit-learn: {p_sk[i]:.4f}%")
