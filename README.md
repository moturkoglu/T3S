## Method

T³S uses accumulated temperature as a proxy for crop development.

<p align="center">
  <img src="assets/t3s_method_figure.png" width="850">
</p>

<p align="center">
  <em>
    Overview of T³S. Instead of sampling observations at uniform calendar-time
    intervals, T³S re-indexes the season by cumulative growing degree days (cGDD)
    and samples observations at equal thermal-time intervals.
  </em>
</p>

For day $i$, growing degree days are computed as

$$
\mathrm{GDD}_i =
\max\left(
0,\,
\frac{T_{\max,i} + T_{\min,i}}{2} - T_{\mathrm{base}}
\right).
$$

The cumulative growing degree days up to day $d$ are then

$$
\mathrm{cGDD}_d =
\sum_{i=1}^{d} \mathrm{GDD}_i.
$$

Instead of sampling satellite observations uniformly in calendar time, T³S
samples them uniformly along the thermal-time axis. The cGDD range is divided
into equal thermal intervals, and the least-cloudy Sentinel-2 observation is
selected from each interval.

The central idea is simple:

**Calendar time tells us when an observation was acquired; thermal time better
reflects where the crop is in its development.**
