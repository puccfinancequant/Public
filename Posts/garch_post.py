import numpy as np
from scipy.optimize import minimize
from arch.data import sp500   # S&P 500, 1999-2018

preco = sp500.load()["Adj Close"]
r = 100 * np.log(preco).diff().dropna().values
r = r - r.mean()   # retornos em %, média zero

def variancia(params, r):
    omega, alpha, beta = params
    s2 = np.empty_like(r)
    s2[0] = r.var()   # ponto de partida
    for t in range(1, len(r)):
        s2[t] = (omega + alpha * r[t-1]**2
                 + beta * s2[t-1])
    return s2

def neg_loglik(params, r):
    s2 = variancia(params, r)
    ll = -0.5 * (np.log(2 * np.pi)
                 + np.log(s2) + r**2 / s2)
    return -ll.sum()

x0 = [0.05, 0.10, 0.85]
limites = [(1e-6, None), (0, 1), (0, 1)]
estac = {"type": "ineq",
         "fun": lambda p: 0.999 - p[1] - p[2]}

res = minimize(neg_loglik, x0, args=(r,),
               method="SLSQP", bounds=limites,
               constraints=estac)
omega, alpha, beta = res.x
print(f"omega={omega:.4f} alpha={alpha:.4f} "
      f"beta={beta:.4f}")

persist = alpha + beta
vol_lp = np.sqrt(omega / (1 - persist) * 252)
meia_vida = np.log(0.5) / np.log(persist)

print(f"persistência: {persist:.4f}")
print(f"vol longo prazo: {vol_lp:.1f}% a.a.")
print(f"meia-vida: {meia_vida:.0f} dias úteis")

vol = np.sqrt(variancia(res.x, r))
s2 = omega + alpha * r[-1]**2 + beta * vol[-1]**2
prev = []
for h in range(22):          # 1 mês útil
    prev.append(s2)
    s2 = omega + persist * s2
prev = np.sqrt(np.array(prev) * 252)
print(f"D+1: {prev[0]:.1f}%   D+22: {prev[-1]:.1f}%")

import matplotlib.pyplot as plt

datas = sp500.load().index[1:]
fig, ax = plt.subplots(2, 1, sharex=True)
ax[0].plot(datas, r, color="gray", lw=0.5)
ax[0].set_ylabel("retorno diário (%)")
ax[1].plot(datas, vol * np.sqrt(252), color="k")
ax[1].set_ylabel("vol condicional (% a.a.)")
plt.show()

from arch import arch_model

m = arch_model(r, mean="Zero", p=1, q=1)
print(m.fit(disp="off").params)
