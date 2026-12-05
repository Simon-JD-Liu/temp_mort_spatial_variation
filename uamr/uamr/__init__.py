"""uamr: uncertainty-aware neural meta-regression of county x decade ER curves.

Modules
    config    paths, constants, MLPConfig and the tuning grid
    io_data   loading / assembling MetaData; the test set is locked
    basis     temperature basis, ER curves, MMT search, curve metric G_i
    features  FeatureScaler (log + z-score fitted on training rows only)
    likelihood Gaussian NLL, curve MSE, PsiByDecade
    metareg   ML meta-regression (Models 0, 1) and Psi for fixed residuals
    models    the MLP mean function (Models 2, 3)
    train     full-batch training loop with train / dev loss histories
    cv        CV rounds, tuning runs, benchmarks
    evaluate  NLL tables, tau(T), R^2_curve / R^2_het, support-restricted tau, chi^2 calibration
    plots     plotting style and helpers
    final     final fits on the whole pool, seed ensembles
"""
from . import basis, config, features, io_data, likelihood, metareg, models, plots, train, cv, evaluate, final  # noqa: F401
