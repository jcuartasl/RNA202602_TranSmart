# Fundamentación matemática M1 (P2)

Notación: $y_{r,t}$ pasajeros de la ruta $r$ el día $t$; $\hat y$ pronóstico puntual; $q_\tau$ cuantil $\tau$.

## 1. Pérdida para conteos
**Poisson.** $y\sim\text{Poisson}(\lambda)$, $p(y)=e^{-\lambda}\lambda^y/y!$. Con $\lambda=\exp(f_\theta(x))>0$:
$$\ell(\theta)=-\log p(y)=\lambda-y\log\lambda+\log y!$$
Gradiente respecto a $\eta=\log\lambda$: $\partial\ell/\partial\eta=\lambda-y$ (error simple). Supone $\mathrm{Var}(y|x)=\mathbb E[y|x]$.

**Binomial negativa (NB2).** $\lambda\sim\text{Gamma}$ con media $\mu$ y forma $r=1/\alpha$; marginalizando:
$$p(y)=\frac{\Gamma(y+r)}{\Gamma(r)\,y!}\Big(\frac{r}{r+\mu}\Big)^{r}\Big(\frac{\mu}{r+\mu}\Big)^{y},\qquad \mathrm{Var}(y)=\mu+\alpha\mu^2.$$
$\alpha\to0$ recupera Poisson. Si el índice de dispersión $\mathrm{Var}/\text{media}\gg1$ (`losses.dispersion_index`), Poisson subestima la incertidumbre y conviene NB.

## 2. Pérdida cuantílica (pinball)
$$\rho_\tau(u)=\tau\max(u,0)+(1-\tau)\max(-u,0),\quad u=y-q.$$
**Desde un modelo probabilístico:** la densidad Laplace asimétrica $p(y|q)\propto\exp(-\rho_\tau(y-q))$ da $-\log p=\rho_\tau(y-q)+c$; maximizar verosimilitud = minimizar pinball.
**Por qué el minimizador es el cuantil:** $\mathbb E\rho_\tau(y-q)$ tiene derivada $-\tau\,P(y>q)+(1-\tau)P(y\le q)=F(q)-\tau$; se anula en $F(q)=\tau$.

## 3. Métricas
- $\text{MAE}=\overline{|y-\hat y|}$, $\text{RMSE}=\sqrt{\overline{(y-\hat y)^2}}$ (agrupadas sobre las filas).
- **MASE estacional** (Hyndman & Koehler, 2006): $\text{MASE}=\overline{|y-\hat y|/s}$, con $s=\frac1{n-m}\sum_{t=m+1}^{n}|y_t-y_{t-m}|$ calculada en el período fijo de entrenamiento (`2021-07-01` a `2022-12-31`, $m=7$), igual que P1. Si $s=0$ o hay pocos datos: NaN (se cuenta en `n_mase_undefined`). La métrica principal agregada es la media macro por ruta (`ALL_MACRO`, cada ruta pesa igual); `ALL_POOLED` queda como diagnóstico de filas agrupadas.
- **Cobertura P90:** $\overline{\mathbb 1\{y\le \hat q_{0.9}\}}$. 0,90 es referencia de calibración, no garantía; el P90 es **unilateral**, no un intervalo de confianza del 90 %.
- Cruce de cuantiles: se impone $\hat q\ge\hat y$ y se reporta cuántas filas cambiaron.

## 4. Dimensionamiento (por circuito = ida + regreso, por día)
Sea $s$ asientos, $\omega$ ocupación objetivo, $H$ horas de operación, $c$ ciclo (h) de la vuelta redonda, $h_d$ horas efectivas por conductor, $a$ ausentismo, $D_{\text{ida}},D_{\text{reg}}$ demanda de cada sentido (puntual o P90, × multiplicador).
$$\text{dep}_k=\lceil D_k/(s\,\omega)\rceil,\quad V_{\text{viajes}}=\max(\text{dep}_{\text{ida}},\text{dep}_{\text{reg}},\text{mín})$$
$$L=\max(1,\lfloor H/c\rfloor),\qquad \text{vehículos}=\lceil V_{\text{viajes}}/L\rceil$$
$$\text{conductores}=\max\Big(\Big\lceil\tfrac{\text{vehículos}}{1-a}\Big\rceil,\ \Big\lceil\tfrac{V_{\text{viajes}}\,c}{h_d(1-a)}\Big\rceil\Big)$$
Decisiones de diseño (documentadas): (i) un vehículo que hace una vuelta redonda atiende **ambos** sentidos → se usa el **máximo**, no la suma; (ii) el ausentismo infla también el mínimo simultáneo (un conductor por vehículo) — configurable con `absenteeism_on_simultaneous`; (iii) antes de `ceil/floor` se redondea a 9 decimales para evitar $2.0000000001\to3$; (iv) es una aproximación **agregada diaria**: sin horarios, picos intradía ni reposicionamiento.
**Escalones:** por los `ceil`, $-10\%$ de demanda no implica $-10\%$ de flota (ver `m1_rounding_steps.png` y el test `test_demand_plus_minus_10pct_not_proportional`).

## 5. Valor del pronóstico y costo relativo
Con $C_u$ (costo por pasajero no atendido) y $C_o$ (costo por unidad de capacidad sobrante), el costo esperado de fijar capacidad $q$ es $C_u\mathbb E(D-q)^+ + C_o\mathbb E(q-D)^+$; su derivada $-C_uP(D>q)+C_oP(D\le q)=0$ da
$$F(q^*)=\frac{C_u}{C_u+C_o}=\tau^*,$$
que coincide con el pinball ($C_u=\tau$, $C_o=1-\tau$). `costs.newsvendor_tau` convierte $C_o$ a «por plaza» dividiendo el costo del vehículo-día entre sus plazas diarias.
**Punto de cambio puntual→P90:** con $U$ pasajeros sin atender y $S$ vehículos-día sobrantes, $\text{costo}/C_o^{veh}=U\,r+S$, $r=C_u/C_o^{veh}$. P90 conviene si $r>r^*=(S_{90}-S_{pt})/(U_{pt}-U_{90})$ (`costs.breakeven_ratio`).
- Pasajeros sin atender (por sentido): $\max(0,\,D^{real}-\text{vehículos}\cdot L\cdot s\cdot \text{límite físico})$.
- Vehículos-día sobrantes: $\max(0,\text{vehículos}_{plan}-\text{vehículos}_{oráculo})$, con oráculo = misma fórmula sobre la demanda observada.
- Evaluación con orígenes **sin solapamiento** (cada fecha cuenta una vez); `step_days` debe dividir al horizonte.

## 6. Limitaciones
Solo se observa el abordaje en terminal de origen; el regreso es otra serie (rutas sin serie de regreso quedan con `return_assumed=True`); la demanda observada está limitada por la oferta (subestima la real y, por tanto, los faltantes); el costo de los faltantes y las horas efectivas de conducción son un supuesto documentado hasta definirse con turnos reales; la jornada máxima legal no se convierte directamente en horas efectivas de conducción. Los 17 ciclos se documentan en `data/processed/forecasting/p2_route_cycles.csv` con distancias viales consultadas en Google Maps el 2026-11-30, velocidad comercial supuesta de 45 km/h y 1 h total de terminales. Para C01-C03, que tienen ambos sentidos en P1, se consultó cada sentido: $c=(d_{ida}+d_{regreso})/45+1$. Para C04-C17, que no tienen regreso P1, se supone $d_{regreso}=d_{ida}$: $c=2d/45+1$. Validar velocidades y terminales con GPS e itinerarios; el fallback global de 4 h queda para rutas fuera de P1.


