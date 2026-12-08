import warnings
from functools import partial

import numpy as np
from scipy.optimize import curve_fit


def lacey_mixing_curve(time, k, tau, m0):
    """Curve for the Lacey mixing model.

    The Lacey mixing model is a exponential model that describes the 
    mixing of a binary system. The model is classically defined as [1] 
    [2]:

    .. math:: 
    
        M(t) = 1 - (1 - M_0) e^{-kt}

    where :math:`M(t)` is the Lacey mixing index at time :math:`t`, 
    :math:`M_0` is the initial Lacey Mixing index, :math:`k` is the 
    mixing rate constant, and :math:`t` is the time.

    An extension of the Lacey mixing model to include a time constant
    :math:`\\tau` to allow for delayed onset of exponential mixing 
    mixing behavior was proposed by Ratnayake et al. [2]:

    .. math::

        M(t) = max(1 - (1 - M_0) e^{-k(t - \\tau)}, M_0)

    This mixing model is used to fit the mixing data as with no delayed
    onset of exponential mixing Ratnayake et al.'s model reduces to the
    classical Lacey mixing model.

    References
    ----------

    [1] Lacey PM. Developments in the theory of particle mixing. 
        Journal of applied chemistry. 1954 May;4(5):257-68.

    [2] Ratnayake P, Chandratilleke R, Bao J, Shen Y. A soft-sensor 
        approach to mixing rate determination in powder mixers. Powder 
        Technology. 2018 Aug 1;336:493-505.

    
    Parameters
    ----------
    time : array-like
        The time data for the lacey mixing index.
    k : float
        The rate constant with units of inverse time.
    tau : float
        The time constant. Allows for delayed onset of exponential 
        mixing.
    m0 : float
        The initial value of the Lacey mixing index.

    Returns
    -------
    array-like
        The predicted values for the Lacey mixing curve.

    Raises
    ------
    TypeError
        If time is not an array-like object.
    TypeError
        If k is not an integer or float.
    TypeError
        If tau is not an integer or float.
    TypeError
        If m0 is not an integer or float.
    """
    # check time is array-like and convert to numpy array
    if not isinstance(time, (list, tuple, np.ndarray)):
        raise TypeError("time must be an array-like object")
    time = np.asarray(time)

    for name, val in (("k", k), ("tau", tau), ("m0", m0)):
        if not isinstance(val, (int, float)):
            raise TypeError(f"{name} must be an integer or float")

    # For t <= tau the model gives M = m0. Clamping (time - tau) at 
    # zero reproduces this exactly for any m0 (the exponent becomes 0, 
    # so exp(...) = 1 and M = 1 - (1 - m0) = m0), and keeps the exponent
    # non-positive, preventing overflow warnings in np.exp for large k.
    #
    # For t > tau, the expression stays >= m0 only if m0 <= 1 and 
    # k >= 0. If m0 > 1 (possible through noise in the Lacey index) or 
    # k < 0, it falls below m0, and the second np.maximum enforces the 
    # floor M >= m0.
    dt = np.maximum(time - tau, 0.0)
    return np.maximum(1 - (1 - m0) * np.exp(-k * dt), m0)

    
def lacey_mixing_curve_fit(time, m, t0=0, tend=None,
                           n_tau_starts=10, k_starts=(0, 0.1, 1, 10)):
    """Fit the Lacey mixing curve to the data.

    The Lacey mixing model is a exponential model that describes the 
    mixing of a binary system. The model is classically defined as [1] 
    [2]:

    .. math:: 
    
        M(t) = 1 - (1 - M_0) e^{-kt}

    where :math:`M(t)` is the Lacey mixing index at time :math:`t`, 
    :math:`M_0` is the initial Lacey Mixing index, :math:`k` is the 
    mixing rate constant, and :math:`t` is the time.

    An extension of the Lacey mixing model to include a time constant
    :math:`\\tau` to allow for delayed onset of exponential mixing 
    mixing behavior was proposed by Ratnayake et al. [2]:

    .. math::

        M(t) = max(1 - (1 - M_0) e^{-k(t - \\tau)}, M_0)

    This mixing model is used to fit the mixing data as with no delayed
    onset of exponential mixing Ratnayake et al.'s model reduces to the
    classical Lacey mixing model.

    References
    ----------

    [1] Lacey PM. Developments in the theory of particle mixing. 
        Journal of applied chemistry. 1954 May;4(5):257-68.

    [2] Ratnayake P, Chandratilleke R, Bao J, Shen Y. A soft-sensor 
        approach to mixing rate determination in powder mixers. Powder 
        Technology. 2018 Aug 1;336:493-505.

    
    Parameters
    ----------
    time : array-like
        The time data for the lacey mixing index.
    m : array-like
        The lacey mixing index data.
    t0 : int or float
        The time at which mixing begins by default 0.
    tend : int or float, optional
        The time at which mixing ends, by default None. If None, then
        all the time data from the start time will be used.
    n_tau_starts : int, optional
        The number of starting points for the time constant tau to use
        in the curve fitting, by default 10.
    k_starts : array-like, optional
        The starting points for the rate constant k to use in the curve
        fitting, by default (0, 0.1, 1, 10).
        
    Returns
    -------
    popt : array-like
        The optimal values for the parameters k and tau.
    pcov : 2D array
        The estimated covariance of popt as returned by curve_fit.
    time_mixing : array-like
        The time data for the mixing period used in the fit.
    m_mixing : array-like
        The lacey mixing index data for the mixing period used in the
        fit.
    m_fit : array-like
        The predicted lacey mixing index values for the mixing period 
        calculated using the optimal parameters.

    Raises
    ------
    TypeError
        If time is not an array-like object.
    TypeError
        If m is not an array-like object.
    TypeError
        If t0 is not an integer or float.
    TypeError
        If tend is not an integer or float.
    ValueError
        If time and m are not the same length.
    ValueError
        If there are fewer than 3 data points between t0 and tend.
    RuntimeError
        If the Lacey fit failed from every starting point.
    UserWarning
        If the Lacey mixing curve fit returned a flat line, try adjusting
        the start and end times for the fit.
    """
    if not isinstance(time, (list, tuple, np.ndarray)):
        raise TypeError("time must be an array-like object")
    time = np.asarray(time)

    if not isinstance(m, (list, tuple, np.ndarray)):
        raise TypeError("m must be an array-like object")
    m = np.asarray(m)

    if not isinstance(t0, (int, float)):
        raise TypeError("t0 must be an integer or float")
    
    if tend is None:
        tend = time[-1]
    elif not isinstance(tend, (int, float)):
        raise TypeError("tend must be an integer or float")
    
    if len(time) != len(m):
        raise ValueError("time and m must be the same length")

    mixing_indices = (time >= t0) & (time <= tend)
    time_mixing = time[mixing_indices]

    if len(time_mixing) < 3:
        raise ValueError(f"Fewer than 3 data points between t0={t0} and tend={tend}.")
    
    m_mixing = m[mixing_indices]
    m0 = m_mixing[0]

    partial_lacey_mixing_curve = partial(lacey_mixing_curve, m0=m0)

    best = None
    for tau0 in np.linspace(t0, tend, n_tau_starts, endpoint=False):
        for k0 in k_starts:
            try:
                popt, pcov = curve_fit(
                    partial_lacey_mixing_curve, 
                    time_mixing, 
                    m_mixing,
                    p0=(k0, tau0),
                    bounds=([0, t0], [np.inf, tend]),
                    maxfev=10000,
                )
            except RuntimeError:
                continue

            # Compute the sum of squared errors for this fit
            sse = np.sum(
                (m_mixing 
                 - partial_lacey_mixing_curve(time_mixing, *popt)
                 ) ** 2
            )

            # If this fit is better than the best fit so far, 
            # update the best fit
            if best is None or sse < best[0]:
                best = (sse, popt, pcov)

    # If no fit was successful, raise an error
    if best is None:
        raise RuntimeError(
            "Lacey fit failed from every starting point."
        )

    _, popt, pcov = best
    m_fit = partial_lacey_mixing_curve(time_mixing, *popt)

    # If all fit values are within 1e-6 of each other, warn the user 
    # that the fit is a flat line
    if np.ptp(m_fit) < 1e-6:
        warnings.warn(
            ("Lacey mixing curve fit returned flat line, "
             "try adjusting the start and end times for the fit."),
            UserWarning,
        ) 

    return popt, pcov, time_mixing, m_mixing, m_fit